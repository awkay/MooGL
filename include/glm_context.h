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
 * glm_context.h
 * MGL
 *
 */

#ifndef glm_context_h
#define glm_context_h

#include <string.h>
#include <stdio.h>
#include <assert.h>
#include <stdint.h>
#include <pthread.h>

#include <mach/vm_types.h>
#include <glslang_c_interface.h>
#include <glslang_c_shader_types.h>

#include "glm_dispatch.h"

#include "hash_table.h"

#include "mgl_compat.h"

// defines above set sizes in glm_params
#include "glm_params.h"
#include "mgl_reflect.h"

#ifdef DEBUG
#define DEBUG_LEVEL 3
#endif

#if defined(DEBUG_LEVEL) && DEBUG_LEVEL > 0
 #define DEBUG_PRINT(fmt, args...) fprintf(stderr, "DEBUG: %s:%d: " fmt, \
    __func__, __LINE__, ##args)
#else
 #define DEBUG_PRINT(fmt, args...) /* Don't do anything in release builds */
#endif


// macros because I get tired of write if this and that then return
#define RETURN_ON_FAILURE(_expr_) if (_expr_ == false) { printf("failure %s:%d\n",__FUNCTION__,__LINE__); return; }
#define RETURN_FALSE_ON_FAILURE(_expr_) if (_expr_ == false) { printf("failure %s:%d\n",__FUNCTION__,__LINE__); return false; }
#define RETURN_FALSE_ON_NULL(_expr_) if (_expr_ == NULL) { printf("failure %s:%d\n",__FUNCTION__,__LINE__); return false; }
#define RETURN_NULL_ON_FAILURE(_expr_) if (_expr_ == false) { printf("failure %s:%d\n",__FUNCTION__,__LINE__); return NULL; }
#define RETURN_ON_NULL(_expr_) if (_expr_ == NULL) { printf("failure %s:%d\n",__FUNCTION__,__LINE__); return; }

#define STATE(_VAR_)     ctx->state._VAR_
// what the contexts of a share group hold in common
#define SHARED(_VAR_)    ctx->state.share->_VAR_
#define STATE_VAR(_VAR_) ctx->state.var._VAR_

#define VAO()   ctx->state.vao
#define VAO_STATE(_val_)   ctx->state.vao->_val_
#define VAO_ATTRIB_STATE(_index_) ctx->state.vao->attrib[_index_]
// the buffer an attribute reads from, which GL reaches through its binding
#define VAO_BINDING(_vao_, _index_) (&(_vao_)->bindings[(_vao_)->attrib[_index_].buffer_bindingindex])
#define VAO_ATTRIB_BINDING(_index_) VAO_BINDING(ctx->state.vao, _index_)

// These really do return. Without that, every error path fell through and kept
// running with the arguments it had just rejected.
#define ERROR_RETURN(_type_) do { ctx->error_func(ctx, __FUNCTION__, _type_); return; } while(0)
#define ERROR_RETURN_VALUE(_type_, _val_) do { ctx->error_func(ctx, __FUNCTION__, _type_); return _val_; } while(0)
#define ERROR_CHECK_RETURN(_expr_, _type_) do { if ((_expr_) == false) { ctx->error_func(ctx, __FUNCTION__, _type_); return; } } while(0)
#define ERROR_CHECK_RETURN_VALUE(_expr_, _type_, _val_) do { if ((_expr_) == false) { ctx->error_func(ctx, __FUNCTION__, _type_); return _val_; } } while(0)

enum {
    _TEXTURE_BUFFER = 0, // duplicate of _TEXTURE_BUFFER_TARGET
    _ARRAY_BUFFER,
    _ELEMENT_ARRAY_BUFFER,
    _UNIFORM_BUFFER,
    _UNIFORM_CONSTANT,
    _SHADER_STORAGE_BUFFER,
    _TRANSFORM_FEEDBACK_BUFFER,
    _QUERY_BUFFER,
    _PIXEL_PACK_BUFFER,
    _PIXEL_UNPACK_BUFFER,
    _ATOMIC_COUNTER_BUFFER,
    _COPY_READ_BUFFER,
    _COPY_WRITE_BUFFER,
    _DISPATCH_INDIRECT_BUFFER,
    _DRAW_INDIRECT_BUFFER,
    _PARAMETER_BUFFER,
    _MAX_BUFFER_TYPES
};

enum {
    _TEXTURE_BUFFER_TARGET = 0, // duplicate of _TEXTURE_BUFFER
    _TEXTURE_1D,
    _TEXTURE_2D,
    _TEXTURE_3D,
    _TEXTURE_RECTANGLE,
    _TEXTURE_1D_ARRAY,
    _TEXTURE_2D_ARRAY,
    _TEXTURE_CUBE_MAP,
    _TEXTURE_CUBE_MAP_ARRAY,
    _TEXTURE_2D_MULTISAMPLE,
    _TEXTURE_2D_MULTISAMPLE_ARRAY,
    _RENDERBUFFER,
    _MAX_TEXTURE_TYPES
};

static_assert(_TEXTURE_BUFFER == _TEXTURE_BUFFER_TARGET, "_TEXTURE_BUFFER != _TEXTURE_BUFFER_TARGET");

// what Metal lets an object stage hand its mesh stage
#define MGL_MAX_TASK_PAYLOAD 16384
#define MGL_MAX_MESH_GROUP_COUNT    65535
#define MGL_MAX_MESH_INVOCATIONS    1024
#define MGL_MAX_MESH_OUTPUT         16368
#define MGL_MAX_TASK_GROUP_TOTAL    4194304
#define MGL_MAX_MESH_GROUP_TOTAL    4194304
// mesh groups one task group can launch on Apple GPUs; a draw asking for more is dropped
#define MGL_METAL_MESH_GRID_MAX     1024
// glInvalidateFramebuffer's attachments: colour i is bit i
#define MGL_INVALIDATE_DEPTH        0x10000
#define MGL_INVALIDATE_STENCIL      0x20000
// the default framebuffer's colour buffers (GL 4.6 17.4.4): COLOR is BACK_LEFT
// double-buffered and FRONT_LEFT single-buffered, which the backend resolves
#define MGL_INVALIDATE_FRONT        0x40000
#define MGL_INVALIDATE_BACK         0x80000
#define MGL_INVALIDATE_COLOR        0x100000

// GL_EXT_mesh_shader, newer than glcorearb.h
#ifndef GL_EXT_mesh_shader
#define GL_EXT_mesh_shader 1
#define GL_MESH_SHADER_EXT                                  0x9559
#define GL_TASK_SHADER_EXT                                  0x955A
#define GL_MAX_TASK_UNIFORM_BLOCKS_EXT                      0x8E68
#define GL_MAX_TASK_TEXTURE_IMAGE_UNITS_EXT                 0x8E69
#define GL_MAX_TASK_IMAGE_UNIFORMS_EXT                      0x8E6A
#define GL_MAX_TASK_UNIFORM_COMPONENTS_EXT                  0x8E6B
#define GL_MAX_TASK_ATOMIC_COUNTER_BUFFERS_EXT              0x8E6C
#define GL_MAX_TASK_ATOMIC_COUNTERS_EXT                     0x8E6D
#define GL_MAX_TASK_SHADER_STORAGE_BLOCKS_EXT               0x8E6E
#define GL_MAX_COMBINED_TASK_UNIFORM_COMPONENTS_EXT         0x8E6F
#define GL_MAX_MESH_UNIFORM_BLOCKS_EXT                      0x8E60
#define GL_MAX_MESH_TEXTURE_IMAGE_UNITS_EXT                 0x8E61
#define GL_MAX_MESH_IMAGE_UNIFORMS_EXT                      0x8E62
#define GL_MAX_MESH_UNIFORM_COMPONENTS_EXT                  0x8E63
#define GL_MAX_MESH_ATOMIC_COUNTER_BUFFERS_EXT              0x8E64
#define GL_MAX_MESH_ATOMIC_COUNTERS_EXT                     0x8E65
#define GL_MAX_MESH_SHADER_STORAGE_BLOCKS_EXT               0x8E66
#define GL_MAX_COMBINED_MESH_UNIFORM_COMPONENTS_EXT         0x8E67
#define GL_MAX_TASK_WORK_GROUP_TOTAL_COUNT_EXT              0x9740
#define GL_MAX_MESH_WORK_GROUP_TOTAL_COUNT_EXT              0x9741
#define GL_MAX_MESH_WORK_GROUP_INVOCATIONS_EXT              0x9757
#define GL_MAX_TASK_WORK_GROUP_INVOCATIONS_EXT              0x9759
#define GL_MAX_TASK_PAYLOAD_SIZE_EXT                        0x9742
#define GL_MAX_TASK_SHARED_MEMORY_SIZE_EXT                  0x9743
#define GL_MAX_MESH_SHARED_MEMORY_SIZE_EXT                  0x9744
#define GL_MAX_TASK_PAYLOAD_AND_SHARED_MEMORY_SIZE_EXT      0x9745
#define GL_MAX_MESH_PAYLOAD_AND_SHARED_MEMORY_SIZE_EXT      0x9746
#define GL_MAX_MESH_OUTPUT_MEMORY_SIZE_EXT                  0x9747
#define GL_MAX_MESH_PAYLOAD_AND_OUTPUT_MEMORY_SIZE_EXT      0x9748
#define GL_MAX_MESH_OUTPUT_VERTICES_EXT                     0x9538
#define GL_MAX_MESH_OUTPUT_PRIMITIVES_EXT                   0x9756
#define GL_MAX_MESH_OUTPUT_COMPONENTS_EXT                   0x9749
#define GL_MAX_MESH_OUTPUT_LAYERS_EXT                       0x974A
#define GL_MAX_MESH_MULTIVIEW_VIEW_COUNT_EXT                0x9557
#define GL_MESH_OUTPUT_PER_VERTEX_GRANULARITY_EXT           0x92DF
#define GL_MESH_OUTPUT_PER_PRIMITIVE_GRANULARITY_EXT        0x9543
#define GL_MAX_PREFERRED_TASK_WORK_GROUP_INVOCATIONS_EXT    0x974B
#define GL_MAX_PREFERRED_MESH_WORK_GROUP_INVOCATIONS_EXT    0x974C
#define GL_MESH_PREFERS_LOCAL_INVOCATION_VERTEX_OUTPUT_EXT  0x974D
#define GL_MESH_PREFERS_LOCAL_INVOCATION_PRIMITIVE_OUTPUT_EXT 0x974E
#define GL_MESH_PREFERS_COMPACT_VERTEX_OUTPUT_EXT           0x974F
#define GL_MESH_PREFERS_COMPACT_PRIMITIVE_OUTPUT_EXT        0x9750
#define GL_MAX_TASK_WORK_GROUP_COUNT_EXT                    0x9751
#define GL_MAX_MESH_WORK_GROUP_COUNT_EXT                    0x9752
#define GL_MAX_TASK_WORK_GROUP_SIZE_EXT                     0x975A
#define GL_MAX_MESH_WORK_GROUP_SIZE_EXT                     0x9758
#define GL_TASK_WORK_GROUP_SIZE_EXT                         0x953F
#define GL_MESH_WORK_GROUP_SIZE_EXT                         0x953E
#define GL_MESH_VERTICES_OUT_EXT                            0x9579
#define GL_MESH_PRIMITIVES_OUT_EXT                          0x957A
#define GL_MESH_OUTPUT_TYPE_EXT                             0x957B
#define GL_UNIFORM_BLOCK_REFERENCED_BY_MESH_SHADER_EXT      0x959C
#define GL_UNIFORM_BLOCK_REFERENCED_BY_TASK_SHADER_EXT      0x959D
#define GL_ATOMIC_COUNTER_BUFFER_REFERENCED_BY_MESH_SHADER_EXT 0x959E
#define GL_ATOMIC_COUNTER_BUFFER_REFERENCED_BY_TASK_SHADER_EXT 0x959F
#define GL_REFERENCED_BY_MESH_SHADER_EXT                    0x95A0
#define GL_REFERENCED_BY_TASK_SHADER_EXT                    0x95A1
#define GL_MESH_SUBROUTINE_EXT                              0x957C
#define GL_TASK_SUBROUTINE_EXT                              0x957D
#define GL_MESH_SUBROUTINE_UNIFORM_EXT                      0x957E
#define GL_TASK_SUBROUTINE_UNIFORM_EXT                      0x957F
#define GL_TASK_SHADER_INVOCATIONS_EXT                      0x9753
#define GL_MESH_SHADER_INVOCATIONS_EXT                      0x9754
#define GL_MESH_PRIMITIVES_GENERATED_EXT                    0x9755
#define GL_MESH_SHADER_BIT_EXT                              0x00000040
#define GL_TASK_SHADER_BIT_EXT                              0x00000080
#endif

enum {
    _VERTEX_SHADER = 0,
    _TESS_CONTROL_SHADER,
    _TESS_EVALUATION_SHADER,
    _GEOMETRY_SHADER,
    _FRAGMENT_SHADER,
    _COMPUTE_SHADER,
    // GL_EXT_mesh_shader
    _TASK_SHADER,
    _MESH_SHADER,
    _MAX_SHADER_TYPES
};

enum {
    _UNIFORM_BASE = 0,
    _TRANSFORM_FEEDBACK_BASE,
    _SHADER_STORAGE_BASE,
    _ATOMIC_COUNTER_BASE,
    _MAX_BASE_TARGET
};

#include "spirv_cross_c.h"

// Upstream SPIRV-Cross adopted MGL's local "uniform constant" resource class and
// named it a plain GL uniform. Enum constants are invisible to the preprocessor,
// so key off the C API version instead: the fork MGL has carried is 0.49.
#if defined(SPVC_C_API_VERSION_MINOR) && SPVC_C_API_VERSION_MINOR >= 60
#define SPVC_RESOURCE_TYPE_UNIFORM_CONSTANT SPVC_RESOURCE_TYPE_GL_PLAIN_UNIFORM
#endif

#define MAX_SPVC_RESOURCE_TYPES 20

enum {
    _UNKNOWN_RES = 0,
    _UNIFORM_BUFFER_RES,
    _UNIFORM_CONSTANT_RES,
    _STORAGE_BUFFER_RES,
    _STAGE_INPUT_RES,
    _STAGE_OUTPUT_RES,
    _STORAGE_OUTPUT_RES,
    _ATOMIC_COUNTER_RES,
    _PUSH_CONSTANT_RES,
    _SEPARATE_IMAGE_RES,
    _SEPARATE_SAMPLERS_RES,
    _ACCEL_STRUCT_RES,
    _RAY_QUERY,
    _MAX_SPIRV_RES
};

#define SHADER_MASK_BIT(_TYPE_)    (0x1 << _TYPE_)
#define VERTEX_SHADER_MASK_BIT  SHADER_MASK_BIT(_VERTEX_SHADER)
#define FRAGMENT_SHADER_MASK_BIT  SHADER_MASK_BIT(_FRAGMENT_SHADER)
#define GEOMETRY_SHADER_MASK_BIT  SHADER_MASK_BIT(_GEOMETRY_SHADER)
#define TESS_CONTROL_SHADER_MASK_BIT  SHADER_MASK_BIT(_TESS_CONTROL_SHADER)
#define TESS_EVALUATION_SHADER_MASK_BIT  SHADER_MASK_BIT(_TESS_EVALUATION_SHADER)
#define COMPUTE_SHADER_MASK_BIT  SHADER_MASK_BIT(_COMPUTE_SHADER)

#define DIRTY_BUFFER_DATA   0x1
#define DIRTY_BUFFER_ADDR   (DIRTY_BUFFER_DATA << 1)

#define DIRTY_TEXTURE_LEVEL 0x1
#define DIRTY_TEXTURE_DATA  (DIRTY_TEXTURE_LEVEL << 1)
#define DIRTY_TEXTURE_PARAM (DIRTY_TEXTURE_DATA << 1)
#define DIRTY_TEXTURE_ACCESS (DIRTY_TEXTURE_PARAM << 1)
// Metal fixes a texture's swizzle in its descriptor, so changing it needs a
// new texture or a view -- the sampler alone will not do it.
#define DIRTY_TEXTURE_SWIZZLE (DIRTY_TEXTURE_ACCESS << 1)

#define DIRTY_FBO_BINDING   0x1
#define DIRTY_FBO_TEX      (DIRTY_FBO_BINDING << 1)

#define DIRTY_RENDBUF       0x1
#define DIRTY_RENDBUF_TEX   (DIRTY_RENDBUF << 1)

#define DIRTY_VAO_BUFFER_BASE  0x1
#define DIRTY_VAO_ATTRIB       (DIRTY_VAO_BUFFER_BASE << 1)

typedef struct {
    unsigned int  count;
    unsigned int  instanceCount;
    unsigned int  first;
    unsigned int  baseInstance;
} DrawArraysIndirectCommand;

typedef struct {
    unsigned int  count;
    unsigned int  instanceCount;
    unsigned int  first;
    int  baseVertex;
    unsigned int  baseInstance;
} DrawElementsIndirectCommand;

// Which bytes of a buffer recorded GPU work may still touch, kept only for
// buffers written while the GPU may be using them (buffers.c, "busy ranges").
// A serial is the context's gpu_epoch after the work was recorded; the range
// is idle once idle_epoch >= serial.
#define MGL_BUSY_USE_RANGES     16
#define MGL_BUSY_WRITE_RANGES   8

typedef struct MGLBusyRange_t {
    size_t      lo, hi;         // bytes [lo, hi) of the storage
    uint64_t    serial;
} MGLBusyRange;

typedef struct MGLBufferBusy_t {
    uint64_t    owner;          // busy_id of the context whose epochs the serials count
    void        *storage;       // the mtl_data the ranges describe
    bool        poisoned;       // used where ranges cannot follow: never write directly again
    uint64_t    all_use;        // the whole buffer is read or written until this serial (0: none)
    uint64_t    all_write;      // the whole buffer is written until this serial (0: none)
    int         nuse, nwrite;
    MGLBusyRange use[MGL_BUSY_USE_RANGES];      // GPU may read or write these
    MGLBusyRange write[MGL_BUSY_WRITE_RANGES];  // GPU may write these
    // the first and last 4-byte words the newest staged blit writes, so an
    // unaligned write next to it can fill its edge bytes
    struct {
        bool        valid;
        uint64_t    serial;
        size_t      first_off, last_off;
        uint8_t     first[4], last[4];
    } edge;
} MGLBufferBusy;

typedef struct BufferData_t {
    GLuint          dirty_bits;
    size_t          buffer_size;
    vm_address_t    buffer_data;
    void            *mtl_data;
    // mtl_data's length, kept so a bind compares sizes without asking Metal
    size_t          mtl_length;
    // the GPU work count when the CPU last had this storage to itself
    uint64_t        write_epoch;
    // bound somewhere a shader, copy or clear writes it
    GLboolean       gpu_written;
    // has been bound where a shader or feedback writes it (SSBO, atomic
    // counter, feedback, buffer texture): it may still be, so a new data
    // store starts out GPU-written too
    GLboolean       shader_bound;
    // a buffer texture views this storage
    GLboolean       texture_view;
    // a buffer texture reads a copy of it: Metal has no three-channel ones
    GLboolean       texture_copied;
    // bound where a shader or feedback writes it: SSBO, atomic counter,
    // feedback, or an image unit through a buffer texture (not set by a
    // buffer texture alone, unlike shader_bound). Set on binding; worked out
    // again from the bindings there are when its first RGB32 view is made
    GLboolean       writable_bound;
    // counted in the share group's copied_writable: it has RGB32 views
    // (copy_views) and is writable_bound
    GLboolean       copy_counted;
    // live RGB32 buffer textures viewing it
    GLuint          copy_views;
    // a resident bindless handle reads it through a buffer texture: any draw
    // may read any byte of it
    GLboolean       bindless;
    // busy ranges, once the buffer has been written while the GPU used it
    struct MGLBufferBusy_t *busy;
    // goes up whenever the CPU changes the contents
    uint32_t        version;
    // moves whenever a binder consumes this buffer's dirty bits; a stage that
    // copied the bytes inline compares it to see if its copy is stale.
    // Unique across all buffers for all time (mglNextBindSerial).
    uint64_t        bind_serial;
    // whether an index range held the restart index, as of version
    struct {
        uint32_t    version;
        size_t      offset;
        GLsizei     count;
        GLenum      type;
        GLuint      index;
        bool        valid;
        bool        holds;
    } restart_scan;
    // whether the whole buffer held a restart index anywhere, as of version,
    // for the index types and restart indices it was asked about; direct
    // draws of ranges leave these alone
    struct {
        uint32_t    version;
        GLenum      type;
        GLuint      index;
        bool        valid;
        bool        holds;
    } restart_whole[4];
    uint8_t         restart_whole_next;
    // float copies of attributes Metal cannot read, made from this version
    // of the contents
    struct {
        void        *mtl_data;
        uint32_t    version;
        GLenum      type;
        GLint       size;
        GLboolean   normalized;
        GLboolean   integer;
        size_t      offset;
        size_t      stride;
    } converted[4];
} BufferData;

#define BUFFER_IMMUTABLE_STORAGE_FLAG   0x1
#define BUFFER_MAP_PERSISTENT_BIT       (BUFFER_IMMUTABLE_STORAGE_FLAG << 1)

typedef struct Buffer_t {
    GLuint name;
    // no other buffer has had it, for as long as the process runs; 0 for the
    // driver's own buffers, which are never asked
    uint64_t uid;
    GLenum target;
    GLuint index;
    GLsizeiptr size;
    GLenum usage;
    GLenum access;
    GLbitfield access_flags;
    GLboolean immutable_storage; // GL_BUFFER_IMMUTABLE_STORAGE
    GLboolean mapped;
    GLuint storage_flags; // GL_BUFFER_STORAGE_FLAGS
    GLsizeiptr mapped_offset;
    GLsizeiptr mapped_length;
    // bound somewhere other than GL_PIXEL_PACK_BUFFER, or named directly: the
    // GPU or another call may use its contents at any time
    GLboolean beyond_pack;
    // glReadPixels calls whose bytes have not been copied in yet, oldest first
    struct PendingRead_t *pending_reads;
    // contexts landing a list they took off pending_reads, outside the lock
    int pending_landing;
    BufferData data;
} Buffer;

typedef struct BufferBaseTarget_t {
    GLuint      buffer;
    GLsizeiptr  offset;
    GLsizeiptr  size;
    Buffer      *buf;
    // bound by glBindBufferBase: the whole buffer, which GL reports as
    // start 0 and size 0
    GLboolean   whole;
} BufferBaseTarget;

// Vertex buffer binding slots -- glBindVertexBuffer and friends. GL asks for 16.
#define MAX_BINDABLE_BUFFERS    16

// The indexed buffer targets each have their own binding space and their own
// spec minimum, so they get their own ceilings rather than one shared number.
#define MAX_UNIFORM_BUFFER_BINDINGS         96
#define MAX_SHADER_STORAGE_BUFFER_BINDINGS  96
#define MAX_ATOMIC_COUNTER_BUFFER_BINDINGS  16
// what the capture machinery can really lay out, which is the spec minimum;
// MGL_XFB_MAX_BUFFERS and MAX_TF_BUFFERS are the same number seen from the
// shader-rewrite and the binding side
#define MAX_TRANSFORM_FEEDBACK_BUFFERS      4

// one array wide enough for the largest of them
#define MAX_BUFFER_BASE_BINDINGS            MAX_UNIFORM_BUFFER_BINDINGS

typedef struct BufferBase_t {
    BufferBaseTarget    buffers[MAX_BUFFER_BASE_BINDINGS];
} BufferBase;

// plain uniforms are stored by their layout location, which GL lets run well
// past the number of buffer binding points
// what GL_MAX_UNIFORM_LOCATIONS reports; the table holds more, and MGL's
// own uniforms live past it so they never take one the application can use.
// glslang keeps a location in 12 bits, 4095 meaning none, and numbers MGL's
// own uniforms after the application's, so all of them, the 128 included,
// have to fit below 4095: past it a number wraps onto location 0 and the link
// fails. Every program holds the table, 9 bytes a location (36 KB).
#define MGL_GL_UNIFORM_LOCATIONS 3967
#define MAX_UNIFORM_LOCATIONS   (MGL_GL_UNIFORM_LOCATIONS + 128)
typedef struct UniformConstants_t {
    // the buffer a location's value lives in; an array's or a struct's lives
    // at its first location only, so no buffer is in two places
    Buffer             *buf[MAX_UNIFORM_LOCATIONS];
    // 4 for float/int uniforms, 8 for double ones. Without this a readback
    // cannot tell stored doubles from stored floats.
    GLubyte             elem_size[MAX_UNIFORM_LOCATIONS];
} UniformConstants;

typedef struct TextureParameter_t {
    GLenum  depth_stencil_mode;
    GLuint  base_level;
    GLfloat border_color[4];
    GLint   border_color_i[4];
    GLuint   border_color_ui[4];
    GLenum  compare_func;
    GLenum  compare_mode;
    GLfloat lod_bias;
    GLenum  min_filter;
    GLenum  mag_filter;
    GLfloat max_anisotropy;
    GLfloat min_lod;
    GLfloat max_lod;
    GLuint  max_level;
    GLboolean swizzled;
    GLenum  swizzle_r;
    GLenum  swizzle_g;
    GLenum  swizzle_b;
    GLenum  swizzle_a;
    GLenum  wrap_s;
    GLenum  wrap_t;
    GLenum  wrap_r;
    void *mtl_data;
} TextureParameter;

typedef struct TextureLevel_t {
    GLboolean complete;
    GLuint width;
    GLuint height;
    GLuint depth;
    size_t pitch;
    GLuint mtl_format;
    size_t  data_size;
    vm_address_t data;
    // the CPU copy holds something the Metal texture does not have yet
    GLboolean cpu_newer;
    // the internal format the level was given; a cube face can differ from
    // the rest, 0 when it is the texture's own
    GLenum given_format;
} TextureLevel;

#define MGL_PROXY_LEVELS 16

// a level of a proxy texture: the size it would have had, or zero
typedef struct {
    GLsizei width, height, depth;
    GLenum internalformat;
} MGLProxyLevel;

enum {
    _CUBE_MAP_POSITIVE_X = 0,
    _CUBE_MAP_NEGATIVE_X,
    _CUBE_MAP_POSITIVE_Y,
    _CUBE_MAP_NEGATIVE_Y,
    _CUBE_MAP_POSITIVE_Z,
    _CUBE_MAP_NEGATIVE_Z,
    _CUBE_MAP_MAX_FACE
};

typedef struct TextureFace_t {
    TextureLevel    *levels;
} TextureFace;

#define DIRTY_SAMPLER_PARAM   0x1
typedef struct Sampler_t {
    GLuint dirty_bits;
    GLuint name;
    TextureParameter params;
    void *mtl_data;
    GLboolean has_handle;   // a bindless handle names it; its parameters are fixed
} Sampler;

typedef struct Texture_t {
    GLuint dirty_bits;
    // mglNoteBind() at its last bind (see there)
    GLuint64 bound_at;
    // the renderer's texture bind pass that last made this texture real
    uint32_t bound_pass;
    GLuint dirty_on_gpu;
    GLboolean is_render_target;
    GLenum access;
    GLboolean immutable_storage;
    GLuint name;
    GLuint target;
    GLuint index;
    GLuint mipmapped;
    GLboolean genmipmaps;
    GLboolean mtl_requires_private_storage; // depth, multi sample
    // bound to an image unit as another format of its size, so Metal has to
    // be told it may be viewed that way
    GLboolean format_view;
    // an image unit asked for another format; the remake waits for a draw
    // that reads it without atomics, which Metal allows only on the texture
    GLboolean format_view_wanted;
    // bound as an image, so Metal has to let shaders write it
    GLboolean image_write;
    // an image unit does atomics on it through a 32-bit integer cast, so its
    // storage is R32 under a view in its own format, however often remade.
    // The Metal format of that storage, signed or not, or 0.
    GLuint atomic_storage;
    TextureParameter params;

    // base level params
    GLenum internalformat;
    // asked for as GL_COMPRESSED_RGBA and the like, though stored plain
    GLboolean generic_compressed;
    // levels given a size that does not fit the chain: legal in GL, but the
    // texture is incomplete until they are given the right one
    GLuint mismatched_levels;
    // a mutable texture's room for levels, which may run past its chain
    GLuint level_slots;
    GLuint width;
    GLuint height;
    GLuint depth;
    GLboolean is_array;
    GLboolean complete;
    GLuint num_levels;
    GLuint mipmap_levels;
    TextureFace faces[6];
    void    *mtl_data;
    // what shaders sample: a view of mtl_data with GL's swizzle and the
    // format's own missing channels folded in, and what it was made for
    void    *mtl_sample_view;
    void    *mtl_sample_base;
    // image views of one Metal texture by shape, and which texture that is
    void    *mtl_image_views;
    void    *mtl_image_views_base;
    GLuint  mtl_sample_key;
    GLsizei samples;
    // glTex*Multisample's fixedsamplelocations was false
    GLboolean variable_sample_locations;
    // an ES texture given as plain GL_DEPTH_COMPONENT or GL_DEPTH_STENCIL,
    // which can be sampled but not rendered to
    GLboolean es_unsized_depth;
    // a buffer texture is a view of one MTLBuffer; which one, so a buffer given
    // new storage gets a new view instead of reading the freed one
    void    *mtl_buffer_src;
    // a texture or image handle was made for it, in any context of the share
    // group: its state is immutable from then on (ARB_bindless_texture)
    GLboolean has_handle;

    // glTextureView: the texture whose storage this one shares (never itself
    // a view), and the part of it this one sees
    struct Texture_t *view_of;
    GLuint  view_min_level;
    GLuint  view_min_layer;
    GLuint  view_num_layers;
    // the original's Metal texture this view was made from, held so it
    // cannot be freed and its address reused while the view still points at it
    void    *mtl_view_src;
    // on an original: how many views share it, and whether its name is gone
    GLuint  view_count;
    GLboolean deleted;

    // GL_ARB_sparse_texture: set before storage, and the levels that can be
    // partly committed; the rest are the tail
    GLboolean sparse;
    GLint   page_index;
    GLuint  sparse_levels;
    GLuint  *sparse_bits;       // a bit per committed page, level after level

    // GL_APPLE_texture_range: kept and answered, as a hint
    void    *apple_range_pointer;
    GLsizei apple_range_length;
    GLenum  apple_storage_hint;

    // GL 1.4's GL_GENERATE_MIPMAP: an upload to the base level remakes the rest
    GLboolean generate_mipmap;

    // On an original: the gpu_epoch of atomic_ctx after the last draw or
    // dispatch whose program does image atomics on a unit bound to it or to a
    // view of it. A Metal blit out of the texture can miss those atomics until
    // an event orders it after them (settleAtomicsOf: in MGLRenderer.m), which
    // clears atomic_ctx.
    uint64_t atomic_epoch;
    void    *atomic_ctx;
} Texture;

// A level the Metal texture has no room for: in a mutable texture, one of a
// size its chain does not have, or one past the end of the chain (GL 4.6
// section 8.17 allows both). It is kept in the CPU copy only.
static inline bool mglLevelCPUOnly(const Texture *tex, GLint level)
{
    return !tex->immutable_storage && !tex->view_of && level > 0 &&
           ((GLuint)level >= tex->mipmap_levels || (level < 32 && (tex->mismatched_levels >> level & 1)));
}

// A view of a sparse texture "is considered to be sparse" (ARB_sparse_texture,
// section 8.18): its Metal texture is a view of the sparse one, which shaders
// cannot write on these GPUs, and it has the root's pages
static inline bool mglTexIsSparse(const Texture *tex)
{
    return tex->sparse || (tex->view_of && tex->view_of->sparse);
}

#define MGL_MAX_SPARSE_SIZE     16384
#define MGL_MAX_SPARSE_3D_SIZE  2048
#define MGL_MAX_SPARSE_LAYERS   2048


// GL 4.6 section 8.17; textures.c
bool mglTextureSamplingComplete(Texture *tex, const TextureParameter *sampler);
bool mglTexParamTarget(GLenum target);
struct ImageUnit_t;
bool mglImageUnitValid(const struct ImageUnit_t *iu);
GLuint mglImageLayers(const Texture *tex, GLuint level);

typedef struct TextureUnit_t {
    Texture *textures[_MAX_TEXTURE_TYPES];
} TextureUnit;

typedef struct ImageUnit_t {
    GLuint unit;
    GLuint texture;
    GLuint level;
    GLboolean layered;
    GLint layer;
    GLenum access;
    GLenum internalformat;
    Texture *tex;
} ImageUnit;

typedef struct BufferBinding_t {
    Buffer  *buffer;
    GLintptr offset;
    GLsizei stride;
    GLuint divisor;
} BufferBinding;

typedef struct VertexAttrib_t {
    GLuint  size;
    GLenum  type;
    GLuint  normalized;
    // the stride glVertexAttribPointer was handed, which GL reports back
    // unchanged; the stride the hardware walks lives on the binding
    GLuint  stride;
    // what glVertexAttribPointer was handed, which GL hands back; the offset
    // the hardware reads from lives on the binding
    GLintptr  pointer;
    GLintptr  relativeoffset;
    GLuint  buffer_bindingindex;
    // set through glVertexAttribLPointer or LFormat: the shader reads doubles
    GLboolean is_long;
    // set through glVertexAttribIPointer or IFormat: the shader reads integers
    GLboolean is_integer;
} VertexAttrib;

typedef struct VertexElementArray_t {
    Buffer  *buffer;
    GLenum  type;
    GLuint  size;
    const void *ptr;
} VertexElementArray;

#define MAX_VIEWPORTS 16

typedef struct ViewportRect_t {
    GLfloat x, y, w, h;
} ViewportRect;

typedef struct ScissorRect_t {
    GLint   x, y;
    GLsizei width, height;
} ScissorRect;

typedef struct DepthRangeVal_t {
    GLdouble znear, zfar;
} DepthRangeVal;

typedef enum {
    _ATTRIB_CONST_FLOAT = 0,
    _ATTRIB_CONST_INT   = 1,
    _ATTRIB_CONST_UINT  = 2
} AttribConstType;

// value a disabled vertex array feeds the shader
typedef struct AttribConstant_t {
    union { GLfloat f[4]; GLint i[4]; GLuint u[4]; } v;
    AttribConstType type;
    // glVertexAttribL* doubles do not fit in the union above, and the shader
    // still wants the narrowed copy, so the exact value rides alongside it.
    GLdouble  d[4];
    GLboolean d_valid;
} AttribConstant;

typedef struct VertexArray_t {
    GLuint dirty_bits;
    unsigned name;
    unsigned enabled_attribs;
    VertexAttrib attrib[MAX_ATTRIBS];
    BufferBinding bindings[MAX_BINDABLE_BUFFERS];
    VertexElementArray element_array;
    void *mtl_data;
} VertexArray;

// The buffers the geometry emulation uses, high enough not to collide with
// the storage buffers a shader declares for itself.
#define MGL_GS_IN_BINDING     12
#define MGL_GS_OUT_BINDING    13
#define MGL_GS_INDEX_BINDING  14

// and where they are pinned in Metal's buffer slots, above everything the
// vertex descriptor and the uniform blocks use
#define MGL_GS_IN_MSL_SLOT    27
#define MGL_GS_OUT_MSL_SLOT   28
#define MGL_GS_INDEX_MSL_SLOT 29

// Point-mode isolines ahead of a geometry shader: each patch gets a fixed
// block of input slots, one per point the highest level could make.
#define MGL_TES_MAX_LEVEL        64
#define MGL_TES_POINTS_PER_PATCH (MGL_TES_MAX_LEVEL * (MGL_TES_MAX_LEVEL + 1))
// isolines drawn as lines: every segment of every line gets two slots
#define MGL_TES_SEGMENTS_PER_PATCH (MGL_TES_MAX_LEVEL * MGL_TES_MAX_LEVEL)
// Triangles and quads cut up on the CPU (tessellator.c): a patch has at most
// 65 x 65 vertices, which is also the grid Metal is asked to run the
// evaluation shader over. Each patch's block in the coordinate buffer is a
// header, the outer levels, then one vec4 per vertex.
#define MGL_TES_GEN_VERTS    ((MGL_TES_MAX_LEVEL + 1) * (MGL_TES_MAX_LEVEL + 1))
#define MGL_TES_GEN_STRIDE   (MGL_TES_GEN_VERTS + 2)
#define MGL_TES_GEN_BINDING  15

typedef struct { float u, v, w; } MglTessCoord;

// Cuts one patch up the way GL does. domain 0 triangles, 1 quads, 2 isolines;
// spacing 0 equal, 1 fractional even, 2 fractional odd. Fills coords with the
// vertices and index with the primitives' vertices (three a triangle, two a
// line, one a point).
// Returns the vertex count, 0 for a dropped patch, -1 when it does not fit.
int mglTessellate(int domain, int spacing, bool point_mode, bool cw,
                  const float outer[4], const float inner[2],
                  MglTessCoord *coords, int max_coords,
                  uint32_t *index, int max_index, int *prim_count);

// Transform feedback writes through storage blocks of its own, starting here.
#define MGL_XFB_FIRST_BINDING 16
#define MGL_XFB_MAX_BUFFERS   MAX_TRANSFORM_FEEDBACK_BUFFERS
#define MGL_XFB_FIRST_MSL_SLOT 22

// where a stage finds the table of buffer lengths .length() reads
#define MGL_BUFFER_SIZES_MSL_SLOT 21
// the table of pointers to a stage's plain uniforms, when they have one
#define MGL_PLAIN_TABLE_MSL_SLOT 20
// where SPIRV-Cross reads gl_DrawID from
#define MGL_DRAW_ID_MSL_SLOT 19
// fragment stage only: whether gl_PointCoord is turned over
#define MGL_POINT_COORD_FLIP_MSL_SLOT 19
// fragment stage only: the GL sample mask
#define MGL_SAMPLE_MASK_MSL_SLOT 18
// where a fragment, or a vertex stage that is a real vertex function, reads
// each texture's LOD bias and border colour
#define MGL_TEX_PARAM_MSL_SLOT        30
#define MGL_VERTEX_TEX_PARAM_MSL_SLOT 18
#define MGL_TEX_PARAM_SLOTS    128

struct Program_t;
bool mglBuildSampleRateFragment(struct GLMContextRec_t *ctx, struct Program_t *pptr);
// head and then msl with its fences in place: the sparse-page check fenced
// under gl_MGLPageChecks, SPIRV-Cross's depth fix-up under gl_MGLClipZeroToOne
// (program.c)
char *mglFenceMsl(const char *head, const char *msl);
char *mglFenceTexWrap(const char *msl);
bool mglBuildBothBuffersFragment(struct GLMContextRec_t *ctx, struct Program_t *pptr);

// a compatibility context's line width, for a geometry stage's lines
#define MGL_GS_WIDE_BINDING 25

// Bindless handles are slots in one table of Metal texture IDs and one of
// sampler IDs. Each texture type a shader reads by handle is its own argument
// buffer. They take the lowest Metal buffer slots; SPIRV-Cross numbers the
// shader's other buffers after them.
#define MGL_BINDLESS_FIRST_MSL_SLOT 0

// Metal takes 16 samplers a stage. A stage that samples more textures than
// that reads them all from one argument buffer instead. IDs start past the
// slots storage images take, so the two never share a texture param slot.
#define MGL_TEX_TABLE_MSL_SLOT  0
#define MGL_TEX_TABLE_SET       7
#define MGL_TEX_TABLE_FIRST_ID  32
#define MGL_METAL_SAMPLERS      16
#define MGL_BINDLESS_MAX_SETS       6
#define MGL_BINDLESS_TEXTURES       32768
#define MGL_BINDLESS_SAMPLERS       1024

// One handle from glGetTextureHandleARB, glGetTextureSamplerHandleARB or
// glGetImageHandleARB. The value is the texture slot in the low half and the
// sampler slot, tagged, in the high half.
typedef struct MglHandle_t {
    GLuint64 value;
    struct Texture_t *tex;          // NULL once the texture is deleted
    GLuint sampler_name;            // 0 for the texture's own sampling state
    GLboolean image;
    GLint level;
    GLboolean layered;
    GLint layer;
    GLenum format;
    GLboolean resident;
    GLenum access;
    GLuint tex_slot;
    GLuint smp_slot;
    void *mtl_texture;              // what the table slot holds now, retained
    void *mtl_base;                 // the texture's Metal object at that time
} MglHandle;

typedef struct MglBindless_t {
    MglHandle *handles;
    GLuint count, cap;
    GLuint next_slot;
    GLuint serial;                  // changes whenever what must be resident does
} MglBindless;

typedef struct MglBindlessSets_t {
    int count;
    GLuint slot[MGL_BINDLESS_MAX_SETS];
    GLboolean is_sampler[MGL_BINDLESS_MAX_SETS];
} MglBindlessSets;

// A vertex stage that writes gl_CullDistance, with no geometry or
// tessellation stage after it (cull_distance.c).
typedef struct CullInfo_t {
    GLint  count;            // gl_CullDistance array size, zero when unused
} CullInfo;

void  mglReadColorFormatAndType(GLMContext ctx, GLenum *format, GLenum *type);
GLenum mglReadColorInternalFormat(GLMContext ctx);
bool  mglDrawFramebufferComplete(GLMContext ctx);
bool  mglConditionalRenderSkips(GLMContext ctx);
void  mglAddStatistic(GLMContext ctx, GLenum target, GLuint64 n);

bool  mglStatisticActive(GLMContext ctx, GLenum target);
bool  mglAnyStatisticActive(GLMContext ctx);
void  mglCountDrawStatistics(GLMContext ctx, GLuint64 vertices, GLuint64 primitives, GLsizei instances);
GLint mglCullDistanceSize(const char *src);

// What the transform feedback rewrite produced and how it laid the capture out.
typedef struct CaptureInfo_t {
    char   *rewritten_src;
    GLint   varying_count;
    GLint   stride_bytes[MGL_XFB_MAX_BUFFERS];  // one recorded vertex, per buffer
    GLint   buffer_count;
    GLboolean separate;
    GLboolean from_shader;      // laid out by the shader's xfb qualifiers
    // behind a geometry stage there is no rewrite, just a table of words to copy
    GLuint *gather;
    GLint   gather_words;
    // where the rewrite's own uniforms and buffers ended up
    GLint   on_loc, base_loc, count_loc;
    GLint   buffer_slot[MGL_XFB_MAX_BUFFERS];
    // behind a geometry stage, the vertex stream each buffer records
    GLint   buffer_stream[MGL_XFB_MAX_BUFFERS];
} CaptureInfo;

bool mglBuildTransformCapture(const char *src, void *shader, char *const *varyings, GLsizei count,
                              GLenum buffer_mode, const char *slot_expr, CaptureInfo *ci);
int  mglTransformCaptureItems(const char *src, void *shader, char *const *varyings, GLsizei count,
                              GLenum buffer_mode, MglXfbItem *items, int max_items,
                              GLint *stride_bytes, GLboolean *from_shader);
void mglFreeCaptureInfo(CaptureInfo *ci);

// What a geometry shader turned into, and what it needs to run.
// where the geometry stage's gl_PrimitiveID reaches the fragment stage, past
// every location GL lets an application use
#define MGL_GS_PRIMITIVE_ID_LOCATION 32

typedef struct GeometryInfo_t {
    GLenum in_primitive;            // points / lines / triangles (+ adjacency)
    GLenum out_primitive;           // points / line_strip / triangle_strip
    GLint  max_vertices;
    GLint  invocations;
    GLint  in_vertices;             // vertices per input primitive
    GLint  out_vertices_per_primitive;
    GLint  slot_capacity;           // vertices one invocation may write
    char  *compute_src;             // the geometry shader, as a compute shader
    char  *passthrough_src;         // the vertex shader that draws its output
    char  *capture_decl;            // what the real vertex shader gains
    GLint  in_stride;               // bytes one captured vertex takes
    GLint  out_stride;              // bytes one emitted vertex takes
    // where each generated buffer landed in Metal, per stage that uses it
    GLint  vs_in_slot;
    GLint  gs_in_slot, gs_out_slot, gs_index_slot;
    GLint  pass_out_slot;
    GLint  pass_wide_slot;          // MglGsWideB, -1 unless the output is lines
    GLint  tes_gen_slot;            // the CPU tessellator's coordinates
    // the three numbers the compute pass is told about this draw
    GLint  prims_loc, indexed_loc, first_loc, stride_loc;
    GLint  per_instance_loc;    // how far apart two instances' vertices sit
    // a geometry stage MGL stands in with for a program that has none takes
    // an odd strip triangle as (i, i + 2, i + 1), not GL's (i + 1, i, i + 2):
    // the same winding, led by the vertex a draw without it takes flat
    // values from
    bool   strip_provoking_first;
    // where each output sits in one emitted vertex, for transform feedback
    // the input interface blocks the geometry stage declared, so the capture
    // injected into the vertex shader can spell them the way IT declares them
    GLint  in_block_count;
    char   in_block_names[8][64];
    char   in_block_insts[8][64];

    GLint  out_count;
    char   out_names[32][64];
    // what an application calls it: a block member is "Block.member", which is
    // the name transform feedback asks for
    char   out_gl_names[32][96];
    char   out_types[32][32];
    GLint  out_offsets[32];
    GLint  out_arrays[32];          // elements, 0 when not an array
    GLint  out_streams[32];         // the vertex stream each one goes to
    bool   writes_primitive_id;
} GeometryInfo;

// Transform feedback behind a geometry stage copies words straight out of the
// emitted vertices: three numbers per word, where from, which buffer, where to.
int mglGsGatherTable(const GeometryInfo *gi, const MglXfbItem *items, int count,
                     GLuint *table, int max_words);
// the vertex stream the output a captured item names goes to
int mglGsItemStream(const GeometryInfo *gi, const MglXfbItem *item);

// Names MGL generates for its own use, which GL must not see and the buffer
// mapping must not try to find a GL object for.
static inline bool mglResourceIsInternal(const char *name)
{
    // MGL's own names run straight on in capitals: mglGsIn, MglXfbB0
    return name && (!strncmp(name, "Mgl", 3) || !strncmp(name, "mgl", 3)) &&
           name[3] >= 'A' && name[3] <= 'Z';
}

void  mglInitLimits(GLMContext ctx);
// really a const glslang_resource_t *, but glslang's header is C++-adjacent
const void *mglGlslangResource(GLMContext ctx);

bool  mglRewriteGeometryShader(const char *src, GeometryInfo *gi, bool stand_in);
char *mglAddTessPointCapture(const char *tes_src, const GeometryInfo *gi);
char *mglAddTessGeneralCapture(const char *tes_src, const GeometryInfo *gi);
char *mglTouchTessInputs(const char *tes_src, const char *writer_src, bool writer_is_control);
int   mglTesIsolineKind(const char *tes_src);    // 0 none, 1 point_mode, 2 lines
// what an evaluation shader's layout(...) in; says: domain 0 triangles, 1
// quads, 2 isolines, -1 none; spacing 0 equal, 1 fractional even, 2 odd
void  mglTesLayout(const char *tes_src, int *domain, int *spacing, bool *cw, bool *points);
// input 0 points, 1 lines, 2 triangles
char *mglPassThroughGeometry(const char *tes_src, int input);
char *mglWideLineGeometry(const char *vs_src, bool triangles);
char *mglCullGeometry(const char *vs_src, int input, bool primitive_id);
char *mglTwinVertexSource(const char *src);
char *mglAddGeometryCapture(const char *vs_src, const GeometryInfo *gi);
void  mglFreeGeometryInfo(GeometryInfo *gi);

// What a subroutine uniform turns into: an int selector named NAME__mglsr,
// and for arrays a dispatch function named NAME__mglcall taking the index.
// How many the rewrite can hold; GL's floor is 256 and 1024.
#define MAX_SUB_FNS_LIMIT     256
#define MAX_SUB_UNIFORM_LIMIT 1024

#define MGL_SUBROUTINE_SUFFIX "_mglsr"
#define MGL_SUBROUTINE_CALL   "__mglcall"
#define MGL_SUBROUTINE_INDEX  "mglsrIndex"

// What the rewrite found, so glGetSubroutineIndex and friends can answer.
typedef struct SubroutineInfo_t {
    char   **fn_names;           // every subroutine function in this stage
    GLuint   fn_count;
    char   **uniform_names;      // every subroutine uniform in this stage
    GLuint  *uniform_array_size;
    char   **uniform_dims;       // each one's array dimensions as written, "[2][3]"
    GLuint  *uniform_compatible; // how many functions each one accepts
    GLuint  *uniform_type;       // which subroutine type each uniform has
    GLint   *uniform_location;   // layout(location), -1 when none was given
    GLuint64 *fn_types;          // the types each function implements, one bit each
    GLuint   *fn_index;          // each function's GL index, from layout(index) or given
    GLuint   uniform_count;
    const char *error;           // set when the shader misuses a subroutine
} SubroutineInfo;

char *mglRewriteSubroutines(const char *src, SubroutineInfo *info, int stage);
// opaque_structs.c: samplers held in uniform structs become uniforms of their own
char *mglFlattenOpaqueStructs(const char *src);

// GL_INVALID_OPERATION when the name is the other kind of object, else GL_INVALID_VALUE
GLenum mglProgramNameError(GLMContext ctx, GLuint name);
GLuint mglNextMapsSerial(void);
GLenum mglShaderNameError(GLMContext ctx, GLuint name);
bool mglOpaqueStructUniformName(const char *gl_name, char *out, size_t size);
bool mglOpaqueStructGLName(const char *flat, char *out, size_t size);
int mglOpaqueStructGLNameAt(const char *flat, const int *idx, char *out, size_t size);
int mglOpaqueStructTakeSizes(char *flat, int *dims, int max);
void  mglForgetBufferTexture(GLMContext ctx, GLuint texture);
void  mglForgetBufferViews(GLMContext ctx, Buffer *ptr);
// what a program's kept executable has, whatever its last link did: for MGL's
// own copies of it (pipeline programs, twins, compat matrices), not for GL
// queries, which refuse or find nothing after a failed link
struct Program_t;
GLint mglUniformLocationOf(struct Program_t *ptr, const GLchar *name);
GLint mglAttribLocationOf(struct Program_t *ptr, const GLchar *name);
GLint mglFragDataLocationOf(struct Program_t *ptr, const GLchar *name);
GLint mglFragDataIndexOf(struct Program_t *ptr, const GLchar *name);
void  mglForgetGroupBufferTextures(const void *group);
void  mglForgetObjectLabel(GLMContext ctx, GLenum identifier, GLuint name, const void *ptr);
void  mglForgetContextLabels(GLMContext ctx);
void  mtlReleaseRetained(void *obj);
void  mtlContextGone(void *obj);
uint64_t mtlGPUTime(void *obj, bool *waited);
void  mglSweepRetiredTextures(GLMContext ctx);
void  mglSweepRetiredRenderbuffers(GLMContext ctx);
void  mglFreeTextureObject(GLMContext ctx, Texture *tex);
bool  mglBufferTextureLevelParam(GLMContext ctx, const Texture *tex, GLenum pname, GLint *out);
bool  mglBufferTextureSource(GLMContext ctx, const Texture *tex, Buffer **buf,
                             GLintptr *offset, GLsizeiptr *size);
// whether attribute a is read from a CPU-converted copy of its buffer
bool  mglAttribNeedsConversion(GLMContext ctx, int a);
uint64_t mglNextBindSerial(void);
// the last serial handed out: while it stands, no buffer's serial has moved
extern uint64_t mglBindSerialLast;
static inline uint64_t mglBindSerialNow(void)
{
    return __atomic_load_n(&mglBindSerialLast, __ATOMIC_RELAXED);
}
// The sample count Metal will actually give: GL lets the driver round up, and
// Metal has 2, 4 and 8. Decided when storage is defined, so every attachment
// reports its final count before any of them reaches Metal.
static inline GLuint mglRoundSamples(GLsizei samples)
{
    GLuint want;

    if (samples <= 0)
        return 0;

    want = samples < 2 ? 2 : (GLuint)samples;

    while (want & (want - 1))
        want++;

    return want;
}

struct Program_t;
void  mglResetSubroutines(GLMContext ctx, struct Program_t *pptr);
void  mglWriteSubroutineSelectors(GLMContext ctx, struct Program_t *to, const SubroutineInfo *si, int stage,
                                  const GLuint *values, GLuint count);
bool  mglSubroutineCompatible(const SubroutineInfo *info, GLuint uniform, GLuint fn);
GLint mglSubroutineSlot(const SubroutineInfo *info, GLuint index);
void  mglFreeSubroutineInfo(SubroutineInfo *info);
bool  mglCopySubroutineInfo(SubroutineInfo *dst, const SubroutineInfo *src);

typedef struct Shader_t {
    GLuint dirty_bits;
    GLuint name;
    GLuint type;
    GLuint glm_type;
    const char *mtl_shader_type_name;
    // GL 4.6 7.14: the concatenation of the strings glShaderSource was given,
    // byte for byte, for SHADER_SOURCE_LENGTH and glGetShaderSource only. NULL
    // when no source is defined (never given, or removed by glShaderBinary).
    char *app_src;
    size_t app_src_len;
    // the text that is compiled: app_src after the compatibility rewrite, or
    // the GLSL a specialized SPIR-V module became
    const char *src;
    // what the source looks like once the preprocessor has had it; the cull
    // distance rewrite needs to see through the application's own macros
    char *pp_src;
    // the source as the last glCompileShader took it: a link takes what was
    // compiled, whatever glShaderSource gave since
    char *compiled_src;
    glslang_shader_t *compiled_glsl_shader;
    // the preprocessed text, when the compile came from the shader cache and
    // made no tree; mglShaderTree makes one from it if something asks
    char *pp_text;
    const char *entry_point;
    char *log;
    int refcount;
    GLboolean delete_status;
    struct {
        void *function;
        void *library;
    } mtl_data;
    // set by glShaderBinary; a SPIR-V module skips the GLSL front end
    void *spirv_binary;
    GLsizei spirv_binary_length;
    GLboolean specialized;
    // what the subroutine rewrite found, empty when the source had none
    SubroutineInfo subroutines;
} Shader;

#define MGL_MSL_TEX_PARAMS      0x1     // reads texture params from spvTexParams
#define MGL_MSL_WRITES_DEPTH    0x2
#define MGL_MSL_POINT_SIZE      0x4
#define MGL_MSL_LAYER_VIEWPORT  0x8     // writes render_target_array_index or viewport_array_index

// A macro set: the macros a stage's MSL is compiled with beyond the plain
// function, a bit each. Each switches on code the MSL fences under it, and is
// set only where a draw needs that code; functionFor:macros: (MGLRenderer.m)
// compiles and keeps the variants. MGL_FN_MACRO_NAMES gives the names by bit.
// A new one takes the next bit, its name, and its MGL_MSL_FENCES flag below;
// mslCacheKey (program.c) hashes the names, so MSL cached with fewer fences
// is never read for a build with more.
//
// Every name here, and every other macro a fence defines or tests, starts
// with gl_MGL. The MSL holds the application's identifiers under their own
// names, so a macro an application could also name would turn its uniform,
// function or local into the macro's value, and the stage would stop
// compiling (MGL_PAGE_CHECKS and SPV_CLIP_ZERO_TO_ONE did). GLSL 4.60 section
// 3.7 makes declaring an identifier that starts with "gl_" a compile-time
// error; names containing "__" are only reserved, an application may still
// declare one. SPIRV-Cross's own gl_ names are fixed built-in names
// (gl_Position, gl_MeshVerticesEXT, ...), none starting gl_MGL.
#define MGL_FN_PAGE_CHECKS       0x1    // gl_MGLPageChecks: storage images' sparse-page checks (mglFenceMsl)
#define MGL_FN_CLIP_ZERO_TO_ONE  0x2    // gl_MGLClipZeroToOne: SPIRV-Cross's depth fix-up left out (glClipControl)
#define MGL_FN_TEX_WRAP          0x4    // gl_MGLTexWrap: the texture-parameter wrapper around sampling (mglFenceTexWrap)
// gl_MGLCoverageVariant: the fragment stage's sample mask and alpha test
// (coverageGuards in program.c); per draw, outside the pipeline key
// (fragmentDrawMacros in MGLRenderer.m)
#define MGL_FN_COVERAGE          0x8
// That is all four bits; a fifth macro needs MGL_MSL_FENCES widened first.
#define MGL_FN_MACRO_COUNT       4      // at most 4: the MGL_MSL_FENCES flags take 4 bits
#define MGL_FN_MACROS            ((1u << MGL_FN_MACRO_COUNT) - 1)
#define MGL_COVERAGE_MACRO       "gl_MGLCoverageVariant"
#define MGL_FN_MACRO_NAMES       { "gl_MGLPageChecks", "gl_MGLClipZeroToOne", "gl_MGLTexWrap", MGL_COVERAGE_MACRO }
#define MGL_FN_MACRO_PREFIX      "gl_MGL"   // every fence macro's, see above
// the KHR_debug id of the report of a variant that could not be compiled
// (functionFor:macros:): told once per function and macro set
#define MGL_FN_VARIANT_FAILED    0x4D474C01u   // "MGL" 1
// compiles of one variant that failed without a compiler error (the compiler
// service gone, say) before it is taken as failed for good
#define MGL_FN_VARIANT_TRIES     3
struct GLMContextRec_t;
// a debug message from the driver itself, as KHR_debug has them (error.c)
void mglDebugEmit(struct GLMContextRec_t *ctx, GLenum source, GLenum type, GLuint id, GLenum severity,
                  const char *text);

// msl_flags: the macros of a set the MSL fences anything under, so a set asked
// of a stage is cut to what it can change: (msl_flags >> 4) & MGL_FN_MACROS
#define MGL_MSL_FENCES_SHIFT     4
#define MGL_MSL_FENCES(m)        ((m) << MGL_MSL_FENCES_SHIFT)
#define MGL_MSL_PAGE_CHECKS      MGL_MSL_FENCES(MGL_FN_PAGE_CHECKS)        // 0x10
#define MGL_MSL_CLIP_ZERO_TO_ONE MGL_MSL_FENCES(MGL_FN_CLIP_ZERO_TO_ONE)   // 0x20
#define MGL_MSL_TEX_WRAP         MGL_MSL_FENCES(MGL_FN_TEX_WRAP)           // 0x40
#define MGL_MSL_COVERAGE         MGL_MSL_FENCES(MGL_FN_COVERAGE)           // 0x80

typedef struct Spirv_t {
    GLuint stage;
    size_t size;
    unsigned int *ir;
    char *msl_str;
    char *entry_point;
    void *mtl_function;
    void *mtl_library;
    void *mtl_compute_pipeline;     // made on the first dispatch, freed with the function
    GLuint msl_flags;               // MGL_MSL_*, what the MSL holds, worked out once
    // SPIRV-Cross made this a vertex function that returns nothing -- it writes
    // no outputs at all -- and Metal refuses to rasterise from one of those
    GLboolean raster_off;
    // the plain uniforms are reached through one table of pointers, too many
    // for a Metal buffer slot each
    GLboolean plain_table;
    // the shader asks how long a buffer is, so the sizes go in a table
    GLboolean needs_sizes;
} Spirv;

#define MGL_NO_LOCATION ((GLuint)-1)

// Metal buffer slots the tessellation plumbing owns. They sit at the top of
// the 31 a stage gets, out of the way of the vertex and uniform buffers.
#define MGL_TESS_VERTEX_OUT_INDEX   30   // vertex-as-compute -> tess control
#define MGL_TESS_CONTROL_OUT_INDEX  29   // tess control -> tess eval, per vertex
#define MGL_TESS_PATCH_OUT_INDEX    28   // tess control -> tess eval, per patch
#define MGL_TESS_LEVEL_INDEX        27   // the tessellation factors
#define MGL_TESS_PARAMS_INDEX       26   // patch size and patch count
#define MGL_TESS_INDEX_INDEX        25   // the element buffer, for indexed patches
// the vertex kernel's attribute constants; 30 is its output, and it never
// captures feedback, so a feedback slot is free
#define MGL_TESS_CONSTANTS_INDEX    23

// What the tessellation stages said about the domain, read back out of the
// SPIR-V at link time so the render pipeline can be built to match.
typedef struct TessInfo_t {
    GLboolean active;
    GLboolean has_control;         // false when the control stage is fixed function
    GLuint    patch_kind;          // SpvExecutionModeTriangles / Quads / Isolines
    GLuint    partition;           // SpvExecutionModeSpacingEqual / Fractional*
    GLuint    winding;             // SpvExecutionModeVertexOrderCw / Ccw
    GLboolean point_mode;
    GLboolean quad_isolines;       // isolines run as quads to feed a geometry shader
    GLboolean isoline_segments;    // ... and handed over as line segments, not points
    // triangles or quads cut up on the CPU and fed to a geometry stage, for
    // transform feedback, point mode, or a geometry shader after them
    GLboolean general;
    GLint     gen_domain, gen_spacing;
    GLboolean gen_cw, gen_points;
    // what the evaluation shader itself declared, for the program queries;
    // the stage Metal runs may be a rewrite with a different layout
    GLint     gl_domain, gl_spacing;
    GLboolean gl_cw, gl_points;
    GLint     patches_loc;         // mglPatchesU, patches per instance, -1 when unused
    GLboolean lower_left;
    GLuint    out_control_points;  // vertices the control shader emits per patch
} TessInfo;

typedef struct SpirvResource_t {
    GLuint  _id;
    GLuint  base_type_id;
    GLuint  type_id;
    const char *name;
    GLuint  set;
    GLuint  binding;
    // a block declared as an instance array is one SPIR-V resource but several
    // GL blocks, each with its own binding; NULL unless array_size > 1
    GLuint  *element_binding;
    // MGL_NO_LOCATION until the linker numbers it across the whole program
    GLuint  location;
    GLboolean explicit_location;    // layout(location) gave it
    GLuint  msl_index;      // the [[buffer(n)]] / [[texture(n)]] slot SPIRV-Cross gave it
    // SPIRV-Cross gave it none, so msl_index is only its binding, a guess
    GLboolean msl_guess;
    GLuint  msl_sampler_index;  // the [[sampler(n)]] slot, for a combined sampler
    GLenum  gl_type;        // GL_FLOAT_VEC4 and friends, recorded at link time
    GLint   array_size;     // 1 unless the uniform is an array; every element of an array of arrays
    // an array of arrays' sizes, outermost first, when it has more than one
    GLint   dims[4];
    GLint   dim_count;
    // GL picks the texture unit from the sampler uniform's value, not from the
    // binding baked into the SPIR-V. glUniform1i writes here.
    GLint   tex_unit;
    // an array of samplers or images has a unit per element; NULL otherwise
    GLint   *element_unit;
    // for uniform and storage blocks: what glGetActiveUniformBlockiv reports
    GLint   block_size;
    // a block's declared size before rounding: where an unsized last array
    // starts, so a binding with nothing bound reports that array as empty
    GLint   fixed_size;
    GLint   member_count;
    // for a uniform that lives inside a block: where it sits in that block
    GLint   block_index;        // -1 for a plain uniform
    GLint   offset;
    GLint   array_stride;
    GLint   matrix_stride;
    GLboolean is_row_major;
    // a storage cube image the shader holds as a 2D array of its faces,
    // because Metal before MSL 4.0 has no atomics on cube textures
    GLboolean cube_as_array;
    // the shader does atomics on this image, which Metal allows only on the
    // texture itself, never through a view of another format
    GLboolean atomic;
    // an atomic counter uniform: the index of the buffer it lives in
    GLint   atomic_buffer;
    // an ES varying's precision, 'h', 'm' or 'l', 0 when not known
    char    precision;
    GLboolean flat;             // a stage input or output declared flat
    GLboolean is_array;         // an array uniform, which GL names "a[0]"
    GLboolean has_binding;      // a sampler or image with a layout(binding)
    GLboolean read_only;        // a storage block the shader cannot write (NonWritable)
} SpirvResource;

static inline GLint mglResourceUnit(const SpirvResource *res, GLint element)
{
    if (element > 0 && res->element_unit && element < res->array_size)
        return res->element_unit[element];

    return res->tex_unit;
}

typedef struct SpirvResourceList_t {
    GLuint  count;
    SpirvResource   *list;
} SpirvResourceList;

typedef struct BufferMap_t {
    GLuint      buffer_base_index;
    GLuint      attribute_mask;
    Buffer      *buf;
    GLintptr    offset;
    GLsizeiptr  size;       // the bound range, 0 for the rest of the buffer
    GLuint      stride;     // vertex stride of the attributes sharing this slot
    GLuint      divisor;    // how many instances share one element, 0 for none
    // what Metal is told the slot's stride is. GL's stride of zero means every
    // vertex reads the same element, which Metal spells as a constant step and
    // a stride that still has to cover the attribute
    GLuint      layout_stride;
    GLubyte     constant_step;
    // the attribute is in a format Metal cannot read, so the slot is fed a
    // float4 copy of it, 16 bytes an element
    GLubyte     converted;
    // which GL buffer kind this slot came from. A shader can write a storage
    // buffer, so it must be a real MTLBuffer; a uniform can go through setBytes.
    GLubyte     gl_buffer_type;
    // a plain uniform's type and element count, 0 for anything else
    GLenum      uniform_type;
    // a plain uniform reached through the stage's table: buffer_base_index is
    // its place in the table, not a Metal slot
    GLubyte     in_table;
    GLint       uniform_count;
    // a block's data size (UNIFORM_BLOCK_DATA_SIZE / BUFFER_DATA_SIZE), 0 for
    // anything else: a uniform block bound to fewer bytes is padded with zeros
    GLuint      need;
    // nothing was bound for the block: buf is the renderer's zero-filled
    // stand-in, and an unsized array in it has length 0
    GLubyte     stand_in;
    // a storage block the shader cannot write, so a stand-in for a short
    // binding is not copied back
    GLubyte     read_only;
} BufferMap;

typedef struct BufferMapList_t {
    GLuint      count;
    BufferMap   buffers[MAX_MAPPED_BUFFERS];
} BufferMapList;

#define MGL_STAGE_EXTRA_UNITS 7

typedef struct Program_t {
    // Every field is marked @program, @link or @struct (the test
    // shared_contexts.every_program_field_says_whose_it_is checks it). When a
    // program in use in two contexts is linked again (relinkInUse, program.c),
    // the struct the contexts draw with is not changed: a new one is made and
    // takes the name. @program: the program object's own, which the new one has
    // (made with them, or given them then); @link: what that link made, which
    // stays with the old struct for as long as a context draws with it; @struct:
    // each struct's own bookkeeping.
    //
    // THE PER-DRAW BLOCK. A draw reads these (processGLState and the draw
    // entry points, MGLRenderer.m; the driver uniform writes, uniforms.c), so
    // they come first, in this order, chosen once: a field added or removed
    // anywhere after the block cannot move one of them, which has cost draws
    // up to 6% twice. The assertions after the struct (MGL_PER_DRAW_FIELD)
    // hold each to directly after the one before; a field joins the block
    // only with a line there, and shared_contexts.every_program_field_says_
    // whose_it_is checks that every field in it has one. Big arrays last:
    // only their first members, or a few elements, are read per draw.
    GLuint dirty_bits;  // @struct
    GLuint name;  // @program
    GLuint  link_serial;  // @link
    // moves with every link and every glUniformBlockBinding or
    // glShaderStorageBlockBinding, in any context of the share group, to a
    // number no other has had (mglNextMapsSerial): the renderer's buffer maps
    // for the program are current while it matches
    GLuint  maps_serial;  // @link
    // does the vertex stage read gl_DrawID; -1 until the first draw asks
    GLint   uses_draw_id;  // @link
    GLint   uses_point_coord;  // @link
    // where the rewritten gl_NumSamples lives, or -1 when the shader never asked
    GLint num_samples_loc;  // @link
    GLint indexed_draw_loc;     // mglIndexedDraw, -1 when gl_BaseVertex is unused @link
    GLint sample_mask_off_loc;  // @link
    GLint depth_range_loc;  // @link
    // the alpha test's two (MGL_COMPAT_PROFILE builds only set them)
    GLint alpha_func_loc;  // @link
    GLint alpha_ref_loc;  // @link
    // The uniforms the driver writes at draw time (alpha test, depth range,
    // gl_NumSamples, the feedback, geometry, tessellation and mesh emulation,
    // the compatibility built-ins): per location, the id of the context
    // storage they live in (mglUniformStorageSlot, uniforms.c), 0 for the
    // program's own. NULL when the link made none. They are each context's
    // state, so two contexts drawing the program write their own.
    GLushort *driver_ids;  // @link
    // where the old built-in uniforms (gl_ModelViewMatrix and the rest) live
    // in this program, found at the first draw after a link (compatibility
    // contexts; NULL in the others)
    void *compat_cache;  // @link
    // per location, where its uniform sits in spirv_resources_list (as list
    // indices, never pointers). Dropped by mglForgetUniformSlots whenever
    // those lists change and built again (mglBuildUniformSlots) once they
    // have, never lazily from a draw; without one the lookups scan.
    struct MglUniformSlot_t *uniform_slots;  // @link
    GLint uniform_slot_count;  // @link
    GLboolean uniform_slots_built;  // @link
    // a link has succeeded at least once, so there is something to run
    GLboolean executable;  // @link
    // the geometry stage takes a different primitive than tessellation makes:
    // it links, but GL refuses to draw with it
    GLboolean tess_geom_mismatch;  // @link
    // whether any stage does image atomics: written at the end of a link,
    // which translated every stage, and only read after (a draw orders the
    // atomics of such a program, MGLRenderer.m)
    GLboolean image_atomics;  // @link
    // gl_CullDistance drops whole primitives, which Metal cannot do; the
    // program draws through a copy with a geometry stage, which does
    CullInfo cull;  // @link
    TessInfo tess;  // @link
    CaptureInfo xfb;  // @link
    Spirv spirv[_MAX_SHADER_TYPES];  // @link
    MglBindlessSets bindless[_MAX_SHADER_TYPES];  // @link
    // entries in a stage's texture argument buffer, 0 when it binds directly
    GLuint tex_table[_MAX_SHADER_TYPES];  // @link
    // GL's view of the program's resources, for the interface queries
    MglResourceTable resources;  // @link
    // indexed by the SPIRV-Cross resource enum, whose highest value has grown
    // over time; sized to cover it rather than to MGL's own shorter list
    SpirvResourceList spirv_resources_list[_MAX_SHADER_TYPES][MAX_SPVC_RESOURCE_TYPES];  // @link
    // a geometry shader becomes a compute pass plus a generated vertex shader
    // (a draw reads compute_src, its first fields)
    GeometryInfo geom;  // @link
    // uniform values belong to the program, not the context (a draw reads
    // elem_size when it writes a driver uniform)
    UniformConstants uniform_constants;  // @link
    // END OF THE PER-DRAW BLOCK
    //
    int refcount;  // @struct
    GLboolean delete_status;  // @program
    Shader *shader_slots[_MAX_SHADER_TYPES];  // @program
    // a second shader attached for a stage that already had one; MGL builds
    // a stage from one shader, but the link still has to see it
    // the stage's other compilation units, linked with the one in shader_slots
    Shader *also_attached[_MAX_SHADER_TYPES][MGL_STAGE_EXTRA_UNITS];  // @program
    glslang_program_t *linked_glsl_program;  // @link
    // glslang writes link locations into the shaders it links, so each link
    // gets its own copies. kept_glsl is borrowed by linked_glsl_program.
    glslang_shader_t *link_glsl[_MAX_SHADER_TYPES][1 + MGL_STAGE_EXTRA_UNITS];  // @link
    glslang_shader_t *kept_glsl[_MAX_SHADER_TYPES][1 + MGL_STAGE_EXTRA_UNITS];  // @link
    GLuint pipeline_refs;   // stages of program pipeline objects naming it, bound or not @struct
    GLuint links_made;              // stages linked, from glslang or the shader cache @link
    // the shader cache has all this link needs, so glslang is not run (program.c)
    GLboolean link_from_cache;  // @link
    char cache_key[65];             // the link's key in the shader cache, empty when it has none @link
    // the uniforms declared inside uniform blocks, which GL lists as active
    // uniforms in their own right
    SpirvResourceList block_uniforms[_MAX_SHADER_TYPES];  // @link
    // atomic counters, which SPIR-V folds into one buffer per binding
    SpirvResourceList atomic_uniforms;  // @link
    struct {
        unsigned x, y, z;
    } local_workgroup_size;  // @link
    void *mtl_data;  // @link
    GLboolean link_status;  // @program
    GLboolean validate_status;  // @program
    char *log;  // @program
    GLboolean separable;  // @program
    GLboolean binary_retrievable_hint;  // @program
    GLint nv_first_loc[2];      // GL_NV_mesh_shader's first group: task, mesh @link
    // the samplers and images as GL lists them: once each, and one per
    // element of an array of structs
    struct SpirvResource_t *opaque_views;  // @link
    GLuint opaque_view_count;  // @link
    // GLSL ES 1.00 may bind two inputs to one attribute; the second reads a
    // spare Metal attribute, and this is the GL one plus 1 for each spare
    GLubyte attrib_alias[31];  // @link
    // the subroutine index chosen per subroutine uniform location, per stage
    GLuint *subroutine_values[_MAX_SHADER_TYPES];  // @link
    // what the subroutine rewrite found, copied at link so the program keeps
    // it after its shaders are detached
    SubroutineInfo subroutines[_MAX_SHADER_TYPES];  // @link
    // GL keeps the recorded varyings on the program, not on the transform
    // feedback object, and they take effect at the next link
    char   **xfb_varyings;  // @program
    GLsizei  xfb_varying_count;  // @program
    GLenum   xfb_buffer_mode;  // @program
    // the same as the last link took them, which the queries report and
    // what MGL links from the program later (wide_lines.c) uses
    char   **linked_xfb_varyings;  // @link
    GLsizei  linked_xfb_count;  // @link
    GLenum   linked_xfb_mode;  // @link
    // the feedback buffers the capturing stage's own xfb qualifiers write, a
    // bit each; zero when the shader leaves capture to the API
    GLuint   xfb_shader_buffers;  // @link
    GLint    xfb_shader_strides[MGL_XFB_MAX_BUFFERS];  // @link
    // GL_EXT_mesh_shader, read out of the SPIR-V at link time
    struct {
        GLuint task_size[3];
        GLuint mesh_size[3];
        GLuint max_vertices;
        GLuint max_primitives;
        GLenum output_type;
        GLuint payload_size;    // 0 when it could not be worked out
    } mesh;  // @link
    // the geometry shader that was linked: the attached one, or one MGL made
    // to carry point-mode isolines, which Metal cannot draw on its own
    struct Shader_t *geom_shader;  // @link
    struct Shader_t *synthetic_gs;  // @link
    Spirv gs_passthrough;  // @link
    // With no fragment shader the vertex function is built to return nothing,
    // for GL_RASTERIZER_DISCARD; this second one still returns a position,
    // so depth and stencil are drawn when the raster is on
    Spirv vs_raster;  // @link
    GLboolean building_vs_raster;  // @link
    // and the opposite: one returning nothing, for drawing with the raster
    // off when there is a fragment shader, made the first time it is needed
    Spirv vs_noraster;  // @link
    GLboolean building_vs_noraster;  // @link
    // the fragment stage again, run once per sample, for GL_SAMPLE_SHADING;
    // made the first time a draw needs it
    Spirv fs_sample_rate;  // @link
    GLboolean building_fs_sample_rate;  // @link
    // the fragment stage writing its colour to both of a window's colour
    // buffers, for GL_FRONT_AND_BACK and GL_LEFT; made the first time a draw
    // needs it
    Spirv fs_both;  // @link
    // glBindAttribLocation and glBindFragDataLocation(Indexed), applied at link
    struct { char *name; GLuint location; GLuint index; } attrib_binds[32], frag_binds[32];  // @program
    GLint attrib_bind_count, frag_bind_count;  // @program
    // what each stage was linked from, and which link this is, so a program
    // pipeline can link its stages together again (pipeline_draw.c)
    char   *stage_src[_MAX_SHADER_TYPES];  // @link
    // and the stage's other shaders, in the order they were attached
    char   *unit_src[_MAX_SHADER_TYPES][MGL_STAGE_EXTRA_UNITS];  // @link
    // the stage as the preprocessor left it, which is what declares what
    char   *stage_pp_src[_MAX_SHADER_TYPES];  // @link
    // for each macro the renderer selects per stage (kFnSelectors, by index),
    // the stages whose MSL fences it, a bit per stage in the low word, worked
    // out once per link: valid while the high word is link_serial + 1. One
    // word each, read and written atomically, since two contexts of a share
    // group may work it out at once. Outside the per-draw block: read when the
    // program or a texture changes, not per draw.
    uint64_t fn_stages[MGL_FN_MACRO_COUNT];  // @link
    GLboolean linked_separable;     // PROGRAM_SEPARABLE as of the last link @link
    // this program again with a geometry stage MGL makes, one set for each
    // context that draws with it (wide_lines.c)
    struct MglTwinSet *twins;  // @link
    // on a twin: the geometry stage it links with, made by MGL
    char *wide_line_gs;  // @program
    // replaced by a relink made while other contexts may draw with it
    // (publishRelink, program.c): no name finds it any more, and the contexts
    // still drawing with it move to the struct that replaced it when they bind
    // again, flush or swap (mglFollowRelinks). Set under the share group's
    // lock, read with a relaxed atomic load by those contexts
    bool superseded;  // @struct
    // that struct, which this one holds a reference on: the program object is
    // in use while any of its executables is (GL 4.6 5.1.3), so deleting it
    // leaves its name until the last context drawing with an old one lets go
    struct Program_t *successor;  // @struct
    // the structs whose successor this is, linked by replaced_next: the next
    // relink moves them all to the struct that replaces this one
    // (publishRelink), so none waits on another in between
    struct Program_t *replaced;  // @struct
    struct Program_t *replaced_next;  // @struct
    // the transform feedback objects, in any context, recording with this
    // struct between Begin and End, paused or not (mglHoldFeedbackProgram);
    // while there are any, no context may link the program (GL 4.6 13.3.2)
    GLuint xfb_users;  // @struct
} Program;

// Program's per-draw block (above): each field directly after the one before
// it, so nothing can be put between them, and the first at the start
#define MGL_PROGRAM_MEMBER(f) (((Program *)0)->f)
#define MGL_PER_DRAW_FIELD(f, prev)                                                           \
    _Static_assert(__builtin_offsetof(Program, f) ==                                         \
                       ((__builtin_offsetof(Program, prev) + sizeof MGL_PROGRAM_MEMBER(prev) + \
                         _Alignof(__typeof__(MGL_PROGRAM_MEMBER(f))) - 1) &                   \
                        ~(_Alignof(__typeof__(MGL_PROGRAM_MEMBER(f))) - 1)),                  \
                   "Program's per-draw block: " #f " must follow " #prev)
_Static_assert(__builtin_offsetof(Program, dirty_bits) == 0, "Program's per-draw block comes first");
MGL_PER_DRAW_FIELD(name, dirty_bits);
MGL_PER_DRAW_FIELD(link_serial, name);
MGL_PER_DRAW_FIELD(maps_serial, link_serial);
MGL_PER_DRAW_FIELD(uses_draw_id, maps_serial);
MGL_PER_DRAW_FIELD(uses_point_coord, uses_draw_id);
MGL_PER_DRAW_FIELD(num_samples_loc, uses_point_coord);
MGL_PER_DRAW_FIELD(indexed_draw_loc, num_samples_loc);
MGL_PER_DRAW_FIELD(sample_mask_off_loc, indexed_draw_loc);
MGL_PER_DRAW_FIELD(depth_range_loc, sample_mask_off_loc);
MGL_PER_DRAW_FIELD(alpha_func_loc, depth_range_loc);
MGL_PER_DRAW_FIELD(alpha_ref_loc, alpha_func_loc);
MGL_PER_DRAW_FIELD(driver_ids, alpha_ref_loc);
MGL_PER_DRAW_FIELD(compat_cache, driver_ids);
MGL_PER_DRAW_FIELD(uniform_slots, compat_cache);
MGL_PER_DRAW_FIELD(uniform_slot_count, uniform_slots);
MGL_PER_DRAW_FIELD(uniform_slots_built, uniform_slot_count);
MGL_PER_DRAW_FIELD(executable, uniform_slots_built);
MGL_PER_DRAW_FIELD(tess_geom_mismatch, executable);
MGL_PER_DRAW_FIELD(image_atomics, tess_geom_mismatch);
MGL_PER_DRAW_FIELD(cull, image_atomics);
MGL_PER_DRAW_FIELD(tess, cull);
MGL_PER_DRAW_FIELD(xfb, tess);
MGL_PER_DRAW_FIELD(spirv, xfb);
MGL_PER_DRAW_FIELD(bindless, spirv);
MGL_PER_DRAW_FIELD(tex_table, bindless);
MGL_PER_DRAW_FIELD(resources, tex_table);
MGL_PER_DRAW_FIELD(spirv_resources_list, resources);
MGL_PER_DRAW_FIELD(geom, spirv_resources_list);
MGL_PER_DRAW_FIELD(uniform_constants, geom);

// the storage buffer binding a wireframe's edge masks are read from, the last
#define MGL_WIDE_HIDE_BINDING 95
_Static_assert(MGL_WIDE_HIDE_BINDING == MAX_SHADER_STORAGE_BUFFER_BINDINGS - 1, "keep the wide-line binding last");

typedef struct {
    struct Program_t *was;      // the program the draw was made with, or NULL
    GLboolean cull, offset_fill;
    GLenum front_face, polygon_mode;
    GLboolean triangles;
    BufferBaseTarget hide;      // what MGL_WIDE_HIDE_BINDING held
    struct Program_t *in_hand;  // the context's twin_in_hand before
} MglWideDraw;

void mglWideLinesEnter(GLMContext ctx, GLenum mode, MglWideDraw *wd);
void mglWideLinesLeave(GLMContext ctx, MglWideDraw *wd);

// A program drawn with a geometry stage MGL adds is drawn with a twin: the
// program again with that stage. Each context has twins of its own, made at
// its first such draw and written at each, so two contexts drawing one
// program at once never share one.
enum {
    MGL_TWIN_CULL = 0,          // + the geometry input (cull_distance.c), 5 of them
    MGL_TWIN_WIDE = 5,          // wide lines
    MGL_TWIN_WIDE_TRI = 6,      // triangles drawn as wide lines
    MGL_TWIN_KINDS = 7
};

typedef struct MglTwinSet {
    struct MglTwinSet *next;
    GLMContext ctx;             // whose they are; NULL once that context has gone
    struct Program_t *twin[MGL_TWIN_KINDS];
    GLuint serial[MGL_TWIN_KINDS];  // the link of the program each was made from
} MglTwinSet;

// a context still drawing with a program another context relinked takes the
// new executable (program.c): called at swap, glFlush and glFinish
void mglFollowRelinks(GLMContext ctx);

struct Program_t **mglTwinSlot(GLMContext ctx, struct Program_t *p, int kind, GLuint **serial);
struct Program_t *mglMakeGeometryTwin(GLMContext ctx, struct Program_t *p, char *gs);
// takes a program MGL linked for itself, and the shaders it made for it, out
// of the share group's tables, leaving their names free; free it with
// mglFreeProgram
void mglHideProgram(GLMContext ctx, struct Program_t *p);
void mglDropGeometryTwin(GLMContext ctx, struct Program_t **twin, GLuint *serial);
void mglDropTwins(GLMContext ctx, struct Program_t *p);
void mglDropContextTwins(GLMContext ctx);

typedef struct {
    struct Program_t *was;      // the program the draw was made with, or NULL
    struct Program_t *in_hand;  // the context's twin_in_hand before
} MglCullDraw;

void mglCullTwinEnter(GLMContext ctx, GLenum mode, MglCullDraw *cd);
void mglCullTwinLeave(GLMContext ctx, MglCullDraw *cd);
void mglCopyProgramState(GLMContext ctx, Program *from, Program *to);

// True once a program has linked a geometry stage. An application may detach
// its shaders after linking, so the attachment is not the thing to ask.
// what was linked: the mesh pipeline in place of the vertex one
static inline bool mglProgramIsMesh(const Program *p)
{
    return p && p->spirv[_MESH_SHADER].msl_str != NULL;
}

static inline bool mglProgramHasGeometry(const Program *p)
{
    return p && p->geom.compute_src != NULL;
}

static inline bool mglProgramCulls(const Program *p)
{
    return p && p->cull.count > 0;
}

typedef struct ProgramPipeline_t {
    GLuint name;
    GLboolean validated;
    Program *stage_programs[_MAX_SHADER_TYPES];  // Programs attached to each stage
    // the stages linked into one program for drawing, and the links it came from
    Program *merged;
    GLuint   merged_from[_MAX_SHADER_TYPES];
    // a generated name is only an object once it is bound or used
    GLboolean created;
    // where glUniform* goes when no program is current (glActiveShaderProgram)
    Program *active;
} ProgramPipeline;

// How many render encoders' worth of occlusion counting a frame can hold.
#define MGL_VISIBILITY_SLOTS 65536

#define MAX_QUERY_STREAMS 4

typedef enum {
    _QUERY_SAMPLES_PASSED = 0,
    _QUERY_ANY_SAMPLES_PASSED,
    _QUERY_ANY_SAMPLES_PASSED_CONSERVATIVE,
    _QUERY_PRIMITIVES_GENERATED,
    _QUERY_TF_PRIMITIVES_WRITTEN,
    _QUERY_TF_OVERFLOW,
    _QUERY_TF_STREAM_OVERFLOW,
    _QUERY_TIME_ELAPSED,
    _QUERY_TIMESTAMP,
    _QUERY_VERTICES_SUBMITTED,
    _QUERY_PRIMITIVES_SUBMITTED,
    _QUERY_VERTEX_SHADER_INVOCATIONS,
    _QUERY_TESS_CONTROL_SHADER_PATCHES,
    _QUERY_TESS_EVALUATION_SHADER_INVOCATIONS,
    _QUERY_GEOMETRY_SHADER_INVOCATIONS,
    _QUERY_GEOMETRY_SHADER_PRIMITIVES_EMITTED,
    _QUERY_FRAGMENT_SHADER_INVOCATIONS,
    _QUERY_COMPUTE_SHADER_INVOCATIONS,
    _QUERY_CLIPPING_INPUT_PRIMITIVES,
    _QUERY_CLIPPING_OUTPUT_PRIMITIVES,
    _MAX_QUERY_TARGETS
} QueryTargetIndex;

typedef struct Query_t {
    GLuint name;
    GLenum target;
    GLuint index;
    GLboolean active;
    GLboolean have_result;
    GLuint64 result;
    // slots in the renderer's visibility buffer while occlusion counting
    GLint visibility_offset;
    GLint visibility_slots;
    GLuint64 start_time;
} Query;

#define MAX_DEBUG_MESSAGES  64
#define MAX_DEBUG_MSG_LEN   256
#define MAX_DEBUG_GROUPS    64
#define MAX_OBJECT_LABEL    256

typedef struct DebugMessage_t {
    GLenum source;
    GLenum type;
    GLuint id;
    GLenum severity;
    GLsizei length;
    char text[MAX_DEBUG_MSG_LEN];
} DebugMessage;

// one glDebugMessageControl setting; GL_DONT_CARE matches anything
typedef struct DebugRule_t {
    GLenum source, type, severity;
    GLuint id;
    GLboolean by_id;
    GLboolean enabled;
} DebugRule;

#define MAX_DEBUG_RULES 1024

typedef struct DebugState_t {
    DebugMessage messages[MAX_DEBUG_MESSAGES];
    GLuint head;              // where the next message goes
    GLuint count;             // how many are queued
    // applied in order; a group's own settings come after its parent's
    DebugRule rules[MAX_DEBUG_RULES];
    GLuint rule_count;
    GLuint group_rules[MAX_DEBUG_GROUPS];   // rule_count when each group was pushed
    DebugMessage groups[MAX_DEBUG_GROUPS];
    GLuint group_depth;
} DebugState;

#define MAX_TF_BUFFERS MAX_TRANSFORM_FEEDBACK_BUFFERS

typedef struct TransformFeedback_t {
    GLuint name;
    GLenum target;
    GLboolean active;
    GLboolean paused;
    GLenum primitive_mode;
    BufferBaseTarget buffers[MAX_TF_BUFFERS];
    char **varyings;
    GLsizei varying_count;
    GLenum buffer_mode;
    // where the next draw appends, in vertices
    GLuint vertices_recorded;
    // what the last finished capture came to, which is what a replay draws
    GLuint vertices_captured;
    // the same for the geometry stage's other vertex streams; stream zero is
    // the two above
    GLuint stream_recorded[4];
    GLuint stream_captured[4];
    GLboolean ever_ended;
    // glGen only reserves the name; the object itself starts existing when
    // something binds it, or when glCreate makes it outright
    GLboolean created;
    // the program whose outputs it records, held from Begin to End
    // (mglHoldFeedbackProgram, program.c)
    struct Program_t *program;
} TransformFeedback;

typedef struct Renderbuffer_t {
    GLuint dirty_bits;
    // mglNoteBind() at its last bind
    GLuint64 bound_at;
    GLuint  name;
    GLboolean is_draw_buffer;
    Texture *tex;
} Renderbuffer;

typedef struct FBOAttachment_t {
    GLuint dirty_bits;
    GLuint textarget;   // GL_RENDERBUFFER for renderbuffers
    GLuint texture;
    GLuint level;
    GLuint layer;
    // glFramebufferTexture on an array, cube or 3D texture attaches every
    // layer at once; the layer-at-a-time calls do not
    GLboolean layered;
    GLbitfield clear_bitmask;
    GLfloat clear_color[4];
    union {
        Texture *tex;
        Renderbuffer *rbo;
    } buf;
} FBOAttachment;

typedef struct Framebuffer_t {
    GLuint dirty_bits;
    // mglNoteBind() at its last bind
    GLuint64 bound_at;
    GLuint  name;
    GLbitfield color_attachment_bitfield;
    // GL keeps the draw buffer per framebuffer, so each one remembers its own
    GLenum draw_buffer;
    // glReadBuffer is kept per framebuffer, like the draw buffers
    GLenum read_buffer;
    // glDrawBuffers names one buffer per shader output, and an attachment named
    // here may not exist yet -- so the list lives on the framebuffer rather than
    // only as a flag on each attachment.
    GLenum draw_buffers[MAX_COLOR_ATTACHMENTS];
    GLsizei n_draw_buffers;
    FBOAttachment color_attachments[MAX_COLOR_ATTACHMENTS];
    FBOAttachment depth;
    FBOAttachment stencil;
    // Default framebuffer parameters (for FBOs with no attachments)
    GLint default_width;
    GLint default_height;
    GLint default_layers;
    GLint default_samples;
    GLboolean default_fixed_sample_locations;
} Framebuffer;

void mglApplyDrawBuffers(GLMContext ctx, struct Framebuffer_t *fbo);
void mglApplyClearsFor(GLMContext ctx, struct Framebuffer_t *fbo);

typedef struct __GLsync {
    GLsizei name;
    void *mtl_event;
    // signalled once the event reaches value; any context can wait on it
    void *shared_event;
    uint64_t value;
    // the context that made it, only ever compared
    void *owner;
    // the renderer's seal count once the command buffer carrying the signal has
    // been committed; 0 for a fence sent when it was made
    uint64_t submit_serial;
    struct __GLsync *next;      // live list, so a bad GLsync can be spotted
#ifdef __cplusplus
} Sync;
#else
} Sync, *__GLsync;
#endif

typedef struct PixelFormat_t {
    GLuint  format;
    GLuint  type;
    GLuint  mtl_pixel_format;
} PixelFormat;

typedef struct GLSLState_t {
    glslang_resource_t  resrc;
    glslang_limits_t    limits;
} GLSLState;

typedef struct PixelStore_t {
    GLboolean   swap_bytes;
    GLboolean   lsb_first;
    GLint row_length;
    GLint image_height;
    GLint skip_rows;
    GLint skip_pixels;
    GLint skip_images;
    GLint alignment;
    // GL 4.2's compressed pixel storage: how big a block is, so row length and
    // the skips can be counted in whole blocks. Zero means not in use.
    GLint compressed_block_width;
    GLint compressed_block_height;
    GLint compressed_block_depth;
    GLint compressed_block_size;
} PixelStore;

/* GL 4.6 8.4.4 / 18.2: rows are row_length (or width) pixels wide padded up to
   the alignment, and the skip_* modes move where the data starts. */
size_t mglPixelStoreRowPitch(const PixelStore *ps, GLsizei width, GLuint pixel_size);
bool   mglPixelStoreGet(GLMContext ctx, GLenum pname, GLint *out);
size_t mglPixelStoreSkipBytes(const PixelStore *ps, GLsizei height, GLuint pixel_size, size_t row_pitch);
size_t mglPixelStoreSkipBytes2D(const PixelStore *ps, GLuint pixel_size, size_t row_pitch);

// gl_NumSamples reaches the shader as an ordinary uniform of this name, which
// is deliberately the same length as gl_NumSamples so the rename is in place.
#define MGL_NUM_SAMPLES_NAME "mglNumSamples"
#define MGL_SAMPLE_MASK_FORCE "mglSampleMaskOff"
// 1 while an element draw runs, 0 for an array draw; scales gl_BaseVertex
#define MGL_INDEXED_DRAW_NAME "mglIndexedDraw"
// gl_DepthRange's near, far and diff, which SPIR-V for GL leaves out
#define MGL_DEPTH_RANGE_NAME "mglDepthRange"
// same length as gl_SampleMask, so the rewrite swaps it in place
#define MGL_SAMPLE_MASK_TMP   "mglSMaskValue"
#define MGL_SAMPLE_MASK_BODY  "mglSampleMaskBody"
// GL_NV_mesh_shader's first group, added to gl_WorkGroupID of the first stage
#define MGL_NV_TASK_FIRST_NAME "mglNvTaskFirst"
#define MGL_NV_MESH_FIRST_NAME "mglNvMeshFirst"

#ifdef MGL_COMPAT_PROFILE
// The alpha test is fixed-function state with nowhere to live in Metal, so a
// fragment shader carries it: these two uniforms hold the compare and the
// reference, and the driver writes them before every draw. A func of zero is
// the test switched off.
#define MGL_ALPHA_FUNC_NAME "mglAlphaTestFunc"
#define MGL_ALPHA_REF_NAME  "mglAlphaTestRef"
#define MGL_ALPHA_BODY      "mglAlphaTestBody"
#endif

// Uniforms MGL's own shader rewrites created. GL never declared them, so
// nothing the application can enumerate should report them.
static inline bool mglIsDriverUniform(const char *name)
{
    if (name == NULL)
        return false;

    if (!strcmp(name, MGL_NUM_SAMPLES_NAME) || !strcmp(name, MGL_SAMPLE_MASK_FORCE) ||
        !strcmp(name, MGL_INDEXED_DRAW_NAME) || !strcmp(name, MGL_DEPTH_RANGE_NAME) || !strncmp(name, "mglNv", 5))
        return true;

    // the geometry rewrite adds its own in any profile; the alpha test only
    // exists in a library with compatibility contexts
    if (!strncmp(name, "mglGs", 5))
        return true;
#ifdef MGL_COMPAT_PROFILE
    if (!strcmp(name, MGL_ALPHA_FUNC_NAME) || !strcmp(name, MGL_ALPHA_REF_NAME))
        return true;
#endif

    return false;
}

// GL_CLAMP is the compatibility profile's old wrap mode, and it clamped to
// the border colour. Store it as the modern spelling so nothing downstream
// has to know it existed.
static inline GLenum mglNormalizeWrapMode(GLenum wrap)
{
#ifdef MGL_COMPAT_PROFILE
    if (wrap == GL_CLAMP)
        return GL_CLAMP_TO_BORDER;
#endif
    return wrap;
}

// The two targets whose storage holds more than one sample per pixel.
static inline bool mglTargetIsMultisample(GLenum target)
{
    return target == GL_TEXTURE_2D_MULTISAMPLE ||
           target == GL_TEXTURE_2D_MULTISAMPLE_ARRAY;
}

// Samples in the framebuffer GL is drawing to; 0 when it is single-sampled.
GLsizei mglDrawFramebufferSamples(GLMContext ctx);
GLsizei mglFramebufferSamples(Framebuffer *fbo);
int mglCapState(GLMContext ctx, GLenum cap);

TransformFeedback *getTransformFeedback(GLMContext ctx, GLuint name);

bool mglTextureObjectParam(const Texture *tex, GLenum pname, GLint *out);
void mglResetImageUnit(GLMContext ctx, GLuint unit);
GLint mglFindNumSamplesLocation(Program *pptr);
GLint mglFindUniformByName(Program *pptr, const char *name);
// the uniforms the driver writes per draw, in each drawing context's storage
// (uniforms.c): marked at the end of a link, found per location, freed with
// the context
void mglAssignDriverStorage(Program *pptr);
struct Buffer_t **mglUniformStorageSlot(struct GLMContextRec_t *ctx, Program *pptr, GLint location);
bool mglMakeDriverStore(struct GLMContextRec_t *ctx);
void mglFreeDriverStore(struct GLMContextRec_t *ctx);
// a transform feedback object's program, held from Begin to End (program.c)
pthread_mutex_t *mglFeedbackBeginLock(struct GLMContextRec_t *ctx);
void mglFeedbackBeginUnlock(pthread_mutex_t *held);
void mglHoldFeedbackProgram(struct GLMContextRec_t *ctx, struct TransformFeedback_t *tf, Program *p);
void mglReleaseFeedbackProgram(struct GLMContextRec_t *ctx, struct TransformFeedback_t *tf);
bool mglUniformIsActive(Program *p, const char *name);
GLint mglArrayOfArraysElement(const char *subs, const GLint *dims, GLint dim_count);
void mglWriteNumSamples(GLMContext ctx, Program *pptr, GLint samples);
void mglWriteDepthRange(GLMContext ctx, Program *pptr);
void mglBuildOpaqueViews(Program *ptr);
void mglFreeOpaqueViews(Program *ptr);
void mglForgetUniformSlots(Program *ptr);
void mglBuildUniformSlots(Program *ptr);
// a successful link starts the program's default-block uniforms over
void mglResetProgramUniforms(GLMContext ctx, Program *pptr);
void mglWriteIndexedDraw(GLMContext ctx, Program *pptr, GLint indexed);
void mglWriteNvMeshFirst(GLMContext ctx, Program *pptr, GLuint first);
char *mglRewriteNvMesh(const char *src, bool task);
GLint mglFindSampleMaskOffLocation(Program *pptr);
void mglWriteSampleMaskOff(GLMContext ctx, Program *pptr, GLint off);
#ifdef MGL_COMPAT_CONTEXTS
void mglCompatForgetBuiltins(Program *prog);
#endif
#ifdef MGL_COMPAT_PROFILE
void mglFindAlphaTestLocations(Program *pptr);
void mglWriteAlphaTest(GLMContext ctx, Program *pptr, GLint func, GLfloat ref);
#endif
void mglWriteProgramUniform(GLMContext ctx, Program *pptr, GLint location, GLint value);


enum {
    dirtyVAO = 0,
    dirtyState,
    dirtyBuffer,
    dirtyTexture,
    dirtyTexParam,
    dirtyTexBinding,
    dirtySampler,
    dirtyShader,
    dirtyProgram,
    dirtyFBO,
    dirtyDrawable,
    dirtyRenderState,
    dirtyAlphaState,
    dirtyImageUnit,
    dirtyBufferBase,
    dirtyCoverage,
    maxDirtyState,
    dirtyAllBit = 31
};

#define DIRTY_VAO       (0x1 << dirtyVAO)
#define DIRTY_STATE     (0x1 << dirtyState)
#define DIRTY_BUFFER    (0x1 << dirtyBuffer)
#define DIRTY_TEX       (0x1 << dirtyTexture)
#define DIRTY_TEX_PARAM   (0x1 << dirtyTexParam)
#define DIRTY_TEX_BINDING (0x1 << dirtyTexBinding)
#define DIRTY_SAMPLER (0x1 << dirtySampler)
#define DIRTY_SHADER    (0x1 << dirtyShader)
#define DIRTY_PROGRAM   (0x1 << dirtyProgram)
#define DIRTY_FBO       (0x1 << dirtyFBO)
#define DIRTY_DRAWABLE      (0x1 << dirtyDrawable)
#define DIRTY_RENDER_STATE  (0x1 << dirtyRenderState)
#define DIRTY_ALPHA_STATE   (0x1 << dirtyAlphaState)
#define DIRTY_IMAGE_UNIT_STATE   (0x1 << dirtyImageUnit)
#define DIRTY_BUFFER_BASE_STATE   (0x1 << dirtyBufferBase)
// the alpha test alone changed: the fragment function's coverage variant may
// be needed or not, and nothing else the pipeline is made from moved
#define DIRTY_COVERAGE  (0x1 << dirtyCoverage)
#define DIRTY_ALL_BIT   ((unsigned)0x1 << dirtyAllBit)    // so we know the dirty all was set.
#define DIRTY_ALL       (0xFFFFFFFF)

typedef struct {
    GLuint dirty_bits;

    // clear request clear_bitmask from glClear to Metal
    GLbitfield  clear_bitmask;

    // the framebuffer glClear was called against; a clear that could not be
    // encoded then must not land on whatever is bound later
    struct Framebuffer_t *clear_framebuffer;

    // opengl state

    // keep these out of the var struct for debugging and access

    GLenum error;

    // KHR_debug
    void *debug_callback;
    const void *debug_user_param;   // glGetError

    GLuint draw_buffer; // GL_DRAW_BUFFER, of whichever framebuffer is bound
    GLuint default_draw_buffer; // the default framebuffer's own draw buffer
    GLuint default_read_buffer; // and its own read buffer
    GLuint read_buffer; // GL_READ_BUFFER
    GLuint max_color_attachments; // GL_MAX_COLOR_ATTACHMENTS
    GLuint max_vertex_attribs; // GL_MAX_VERTEX_ATTRIBS
    ViewportRect  viewport[MAX_VIEWPORTS];      // GL_VIEWPORT
    ScissorRect   scissor[MAX_VIEWPORTS];       // GL_SCISSOR_BOX
    DepthRangeVal depth_range[MAX_VIEWPORTS];   // GL_DEPTH_RANGE
    AttribConstant attrib_constant[MAX_ATTRIBS];
    GLuint         attrib_constant_dirty;
    GLfloat color_clear_value[4]; // GL_COLOR_CLEAR_VALUE

    Buffer *buffers[MAX_BINDABLE_BUFFERS];

    // where indices handed to a draw as a plain pointer are staged, since
    // Metal only ever reads them out of a buffer
    Buffer *client_indices;

    VertexArray *vao;
    Texture     *tex;
    Renderbuffer *renderbuffer;
    Framebuffer *framebuffer;
    Framebuffer *readbuffer;

    GLuint      active_texture; // GL_ACTIVE_TEXTURE
    unsigned    active_texture_mask[TEXTURE_UNITS / 32];
    Texture     *active_textures[TEXTURE_UNITS];
    TextureUnit texture_units[TEXTURE_UNITS];
    Sampler     *texture_samplers[TEXTURE_UNITS];
    ImageUnit   image_units[TEXTURE_UNITS];

    // buffers, textures, renderbuffers, samplers, shaders, programs and syncs,
    // which contexts made to share have in common
    struct MGLShareGroup_t *share;

    HashTable vao_table;
    // texture 0: one per target for the whole context, made the first time
    // something asks for it
    Texture *default_textures[_MAX_TEXTURE_TYPES];
    MGLProxyLevel proxy_levels[_MAX_TEXTURE_TYPES][MGL_PROXY_LEVELS];
    HashTable program_pipeline_table;
    HashTable transform_feedback_table;
    HashTable framebuffer_table;
    HashTable query_table;

    Query *active_query[_MAX_QUERY_TARGETS][MAX_QUERY_STREAMS];
    GLuint active_query_count;      // the non-NULL entries of active_query
    DebugState debug;

    Shader      *shaders[_MAX_SHADER_TYPES];
    Program     *program;
    ProgramPipeline *program_pipeline;
    TransformFeedback *transform_feedback;

    BufferBase  buffer_base[_MAX_BUFFER_TYPES];

    // glsl info
    GLSLState   glsl;

    // pixel pack unpack
    PixelStore  pack;
    PixelStore  unpack;
    
    // metal buffer mappings
    BufferMapList vertex_buffer_map_list;
    BufferMapList fragment_buffer_map_list;
    BufferMapList compute_buffer_map_list;
    // the tessellation stages have their own uniforms, and the control stage
    // runs as compute while the evaluation stage is the draw's vertex function
    BufferMapList tess_control_buffer_map_list;
    BufferMapList tess_eval_buffer_map_list;
    BufferMapList geometry_buffer_map_list;
    // GL_EXT_mesh_shader: Metal's object and mesh stages
    BufferMapList task_buffer_map_list;
    BufferMapList mesh_buffer_map_list;

    // enable / disable caps
    GLMCaps     caps;

    // hints
    GLMHints    hints;
    
    // put at end, big chunk of yuck
    GLMParams   var;
    // the draw about to run reads an element array
    GLboolean draw_indexed;
    // the draw's indices were turned round so flat values come from GL's
    // provoking vertex; feedback recording turns them back
    GLboolean draw_rotated;
} GLMState;

static_assert(TEXTURE_UNITS % 32 == 0, "active_texture_mask holds 32 units a word");

typedef struct GLMContextRec_t *GLMContext;

// GL 4.6 chapter 5: contexts made to share have these objects in common.
// Each keeps its own vertex arrays, framebuffers, transform feedback objects,
// program pipelines and queries.
typedef struct MGLShareGroup_t {
    pthread_mutex_t lock;
    GLMContext *contexts;
    GLuint context_count;
    // buffers with a busy record: draws skip the range bookkeeping when 0
    GLuint busy_buffers;

    HashTable buffer_table;
    HashTable texture_table;
    HashTable shader_table;
    HashTable program_table;
    HashTable renderbuffer_table;
    HashTable sampler_table;

    GLsizei sync_name;
    Sync   *sync_list;          // every sync object still alive

    // deleted textures a framebuffer still had attached; each is freed once
    // no framebuffer points at it
    Texture **retired_textures;
    GLuint retired_texture_count;
    // deleted renderbuffers a framebuffer that was not bound still holds
    struct Renderbuffer_t **retired_renderbuffers;
    GLuint retired_renderbuffer_count;

    // objects one context deleted while another still uses them
    struct { GLenum type; void *obj; } *held;
    GLuint held_count;

    // display lists, which compatibility contexts share
    void *compat_lists;

    // moves whenever a buffer an RGB32 buffer texture copies from may have
    // new contents; a context that sees it move binds its textures again
    uint64_t copied_epoch;

    // buffers both copied by an RGB32 buffer texture and bound where the GPU
    // writes them: while there are none, a texel-fetch barrier has no GPU
    // write to wait for (MGLRenderer.m mtlMemoryBarrier)
    uint32_t copied_writable;
} MGLShareGroup;

// sparse_texture.c
bool mglSparseTarget(GLenum target);
bool mglSparsePageSize(GLMContext ctx, GLenum target, GLenum internalformat, GLsizei samples, GLint size[3]);
GLint mglSparseFormatQuery(GLMContext ctx, GLenum target, GLenum internalformat, GLenum pname);
bool mglSparseTexParam(Texture *tex, GLenum pname, GLint v, GLenum *err);
bool mglSparseTexObjectParam(const Texture *tex, GLenum pname, GLint *out);
// function variants alive in the process (MGL_STAT_FN_VARIANTS_LIVE)
extern uint32_t mgl_fn_variants_live;
size_t mglSparseUnitPages(GLMContext ctx, Texture *tex, GLint level, GLuint base_layer, GLuint *out, size_t cap);
GLenum mglSparseStorageError(GLMContext ctx, Texture *tex, GLsizei levels, GLenum internalformat,
                             GLsizei width, GLsizei height, GLsizei depth);

struct GLMMetalFuncs {
    void *mtlObj;
    void *mtlView;

    void (*mtlBindBuffer)(GLMContext glm_ctx, Buffer *ptr);
    void (*mtlBindTexture)(GLMContext glm_ctx, Texture *ptr);
    void (*mtlSetSwapInterval)(GLMContext glm_ctx, int interval);
    void (*mtlSetView)(GLMContext glm_ctx, void *view);
    GLuint (*mtlBindlessSampler)(GLMContext glm_ctx, TextureParameter *params, GLenum target);
    // indirect < 0: x, y, z groups; otherwise a command at that offset in the indirect buffer
    void (*mtlDrawMeshTasks)(GLMContext glm_ctx, GLuint x, GLuint y, GLuint z, GLintptr indirect, GLuint draw);
    bool (*mtlSparseTileSize)(GLMContext glm_ctx, GLenum target, GLenum internalformat, GLsizei samples,
                              GLuint size[3]);
    bool (*mtlSparseCommit)(GLMContext glm_ctx, Texture *tex, GLint level, GLint x, GLint y, GLint z,
                            GLsizei w, GLsizei h, GLsizei d, GLboolean commit);
    void (*mtlBindlessRelease)(GLMContext glm_ctx, MglHandle *h);
    bool (*mtlBindProgram)(GLMContext glm_ctx, Program *ptr);

    void (*mtlDeleteMTLObj)(GLMContext glm_ctx, void *obj);

    void (*mtlGetSync)(GLMContext glm_ctx, Sync *sync);
    bool (*mtlSyncUnsent)(GLMContext glm_ctx, Sync *sync);
    void (*mtlWaitForSync)(GLMContext glm_ctx, Sync *sync);
    void (*mtlForgetSync)(GLMContext glm_ctx, Sync *sync);

    // KHR_debug, so a GPU capture reads the way the GL code does
    void (*mtlPushDebugGroup)(GLMContext glm_ctx, const char *name);
    void (*mtlPopDebugGroup)(GLMContext glm_ctx);
    void (*mtlLabelObject)(GLMContext glm_ctx, GLenum identifier, GLuint name, const char *label);

    // occlusion counting: start on whatever encoder is live, stop it, and
    // add up what the GPU wrote once it has finished
    void (*mtlQueryBegin)(GLMContext glm_ctx, Query *q);
    void (*mtlQueryEnd)(GLMContext glm_ctx, Query *q);
    void (*mtlQueryResult)(GLMContext glm_ctx, Query *q);

    void (*mtlFlush)(GLMContext glm_ctx, bool finish);
    void (*mtlApplyPendingClears)(GLMContext glm_ctx);
    void (*mtlCommitWork)(GLMContext glm_ctx);
    void (*mtlSwapBuffers)(GLMContext glm_ctx);
    
    void (*mtlClearBuffer)(GLMContext glm_ctx, GLuint type, GLbitfield mask);
    void (*mtlBlitFramebuffer)(GLMContext ctx, GLint srcX0, GLint srcY0, GLint srcX1, GLint srcY1, GLint dstX0, GLint dstY0, GLint dstX1, GLint dstY1, GLbitfield mask, GLenum filter);


    void (*mtlBufferSubData)(GLMContext glm_ctx, Buffer *buf, size_t offset, size_t size, const void *ptr);
    void (*mtlRenameBuffer)(GLMContext glm_ctx, Buffer *buf, bool keep_contents);
    bool (*mtlOrphanBuffer)(GLMContext glm_ctx, Buffer *buf, size_t size);
    bool (*mtlStageBufferWrite)(GLMContext glm_ctx, Buffer *buf, size_t offset, size_t size, const void *data);
    bool (*mtlCopyBufferRange)(GLMContext glm_ctx, Buffer *src, size_t src_off, Buffer *dst, size_t dst_off, size_t size);
    void *(*mtlMapUnmapBuffer)(GLMContext glm_ctx, Buffer *buf, size_t offset, size_t size, GLenum access, bool map);
    void (*mtlFlushBufferRange)(GLMContext glm_ctx, Buffer *buf, GLintptr offset, GLsizeiptr length);

    void (*mtlReadPixels)(GLMContext glm_ctx, void *pixelBytes, GLuint bytesPerRow, GLenum format, GLenum type, GLint x, GLint y, GLsizei width, GLsizei height);
    // a read recorded now and collected later; End with no pixels drops it
    void *(*mtlReadPixelsBegin)(GLMContext glm_ctx, GLenum format, GLint x, GLint y, GLsizei width, GLsizei height);
    void (*mtlReadPixelsEnd)(GLMContext glm_ctx, void *handle, void *pixelBytes, GLuint bytesPerRow, GLenum format, GLenum type);
    bool (*mtlReadPixelsCollect)(GLMContext glm_ctx, void *handle, void *pixelBytes, GLuint bytesPerRow, GLenum format, GLenum type);
    void (*mtlGetTexImage)(GLMContext glm_ctx, Texture *tex, void *pixelBytes, GLuint bytesPerRow, GLenum format, GLenum type, GLint x, GLint y, GLsizei width, GLsizei height, GLuint level, GLuint slice);
    // the texture may be viewed as another format of its size from now on
    void (*mtlAllowFormatViews)(GLMContext glm_ctx, Texture *tex);

    void (*mtlGenerateMipmaps)(GLMContext glm_ctx, Texture *tex);
    bool (*mtlUpdateTexRegion)(GLMContext glm_ctx, Texture *tex, GLuint face, GLuint level, size_t x, size_t y, size_t z, size_t w, size_t h, size_t d);
    // remakes the Metal texture now, keeping what the GPU wrote into the levels
    // the CPU copy has nothing newer for
    bool (*mtlRefreshTexture)(GLMContext glm_ctx, Texture *tex);
    // the pixels x, y, w, h of the attachments in mask need not be kept (GL 4.6 17.4.4)
    void (*mtlInvalidateAttachments)(GLMContext glm_ctx, Framebuffer *fbo, GLuint mask, GLint x, GLint y, GLsizei w, GLsizei h);
    // CGL's kCGLCPSurfaceOpacity: false for a surface the application made non-opaque
    void (*mtlSetSurfaceOpaque)(GLMContext glm_ctx, bool opaque);
    bool (*mtlClearTexRegion)(GLMContext glm_ctx, Texture *tex, GLuint face, GLuint level, size_t x, size_t y, size_t z, size_t w, size_t h, size_t d, const void *texel);
    void (*mtlTexSubImage)(GLMContext glm_ctx, Texture *tex, Buffer *buf, size_t src_offset, size_t src_pitch, size_t src_image_size, size_t src_size, GLuint slice, GLuint level, size_t width, size_t height, size_t depth, size_t xoffset, size_t yoffset, size_t zoffset);
    void (*mtlCopyTexSubImage)(GLMContext glm_ctx, Texture *tex, GLint level, GLint xoffset, GLint yoffset, GLint slice, GLint x, GLint y, GLsizei width, GLsizei height);
    void (*mtlCopyImageSubData)(GLMContext glm_ctx, Texture *srcTex, GLint srcLevel, GLint srcX, GLint srcY, GLint srcZ, Texture *dstTex, GLint dstLevel, GLint dstX, GLint dstY, GLint dstZ, GLsizei width, GLsizei height, GLsizei depth);

    // draw arrays / elements
    void (*mtlDrawArrays)(GLMContext ctx, GLenum mode, GLint first, GLsizei count);
    void (*mtlDrawElements)(GLMContext ctx, GLenum mode, GLsizei count, GLenum type, const void *indices);
    void (*mtlDrawRangeElements)(GLMContext ctx, GLenum mode, GLuint start, GLuint end, GLsizei count, GLenum type, const void *indices);

    // draw arrays / elements instanced
    void (*mtlDrawArraysInstanced)(GLMContext ctx, GLenum mode, GLint first, GLsizei count, GLsizei instancecount);
    void (*mtlDrawElementsInstanced)(GLMContext ctx, GLenum mode, GLsizei count, GLenum type, const void *indices, GLsizei instancecount);

    // draw arrays / elements base vertex
    void (*mtlDrawElementsBaseVertex)(GLMContext ctx, GLenum mode, GLsizei count, GLenum type, const void *indices, GLint basevertex);
    void (*mtlDrawRangeElementsBaseVertex)(GLMContext ctx, GLenum mode, GLuint start, GLuint end, GLsizei count, GLenum type, const void *indices, GLint basevertex);
    void (*mtlDrawElementsInstancedBaseVertex)(GLMContext ctx, GLenum mode, GLsizei count, GLenum type, const void *indices, GLsizei instancecount, GLint basevertex);

    // draw arrays / elements intanced base vertex
    void (*mtlDrawArraysIndirect)(GLMContext ctx, GLenum mode, const void *indirect);
    void (*mtlDrawElementsIndirect)(GLMContext ctx, GLenum mode, GLenum type, const void *indirect);

    void (*mtlDrawArraysInstancedBaseInstance)(GLMContext ctx, GLenum mode, GLint first, GLsizei count, GLsizei instancecount, GLuint baseinstance);
    void (*mtlDrawElementsInstancedBaseInstance)(GLMContext ctx, GLenum mode, GLsizei count, GLenum type, const void *indices, GLsizei instancecount, GLuint baseinstance);
    // ?? running out of names here.
    void (*mtlDrawElementsInstancedBaseVertexBaseInstance)(GLMContext ctx, GLenum mode, GLsizei count, GLenum type, const void *indices, GLsizei instancecount, GLint basevertex, GLuint baseinstance);

    // multi calls of many of the above
    void (*mtlMultiDrawArrays)(GLMContext ctx, GLenum mode, const GLint *first, const GLsizei *count, GLsizei drawcount);
    void (*mtlMultiDrawElements)(GLMContext ctx, GLenum mode, const GLsizei *count, GLenum type, const void *const*indices, GLsizei drawcount);
    void (*mtlMultiDrawElementsBaseVertex)(GLMContext ctx, GLenum mode, const GLsizei *count, GLenum type, const void *const*indices, GLsizei drawcount, const GLint *basevertex);

    void (*mtlMultiDrawArraysIndirect)(GLMContext ctx, GLenum mode, const void *indirect, GLsizei drawcount, GLsizei stride);
    void (*mtlMultiDrawElementsIndirect)(GLMContext ctx, GLenum mode, GLenum type, const void *indirect, GLsizei drawcount, GLsizei stride);


    void (*mtlDispatchCompute)(GLMContext ctx, GLuint num_groups_x, GLuint num_groups_y, GLuint num_groups_z);
    void (*mtlDispatchComputeIndirect)(GLMContext ctx, GLintptr indirect);
    void (*mtlMemoryBarrier)(GLMContext ctx, GLbitfield barriers);
} ;

#define MGL_SPARSE_BUFFER_PAGE_SIZE 65536

// Work recorded before a framebuffer switch sends it to the GPU: fewer command
// buffers than one per pass, while the GPU still starts early in the frame.
// Measured: larger budgets delay the GPU (frame time +6% at 128, +32% at 512
// on 42 switches of 10 draws) for a few microseconds of CPU per commit saved.
#define MGL_COMMIT_WORK_BUDGET 64

typedef struct GLMContextRec_t {
    GLuint      context_flags;

#ifdef MGL_GL_CORE
    struct GLMDispatchTable dispatch;
#endif

#ifdef MGL_COMPAT_CONTEXTS
    // a compatibility profile context's legacy state; NULL in a core one
    struct MGLCompat_t *compat;
#endif

#ifdef MGL_OGL_ES
    // an OpenGL ES context's own state; NULL in a desktop one
    struct MGLES_t *es;
#endif

    struct GLMMetalFuncs mtl_funcs;

    MglBindless bindless;

    int swap_interval;

    // MGL_RENDER_SCALE (MGLenableRenderScale): the default framebuffer of the
    // window is this much of its size in pixels, and frames are upscaled as
    // they are shown; 0 when off. render_scale_linear: upscale bilinearly, not
    // with MetalFX.
    float render_scale;
    bool render_scale_linear;

    // single buffered, as a CGL pixel format without double buffering asks:
    // glFlush and glFinish show what was drawn
    bool present_on_flush;

    // MGL_SWAP_UNDEFINED (environment or MGLset): the back buffer is undefined
    // after a swap, as GLX, EGL's default and CGL without kCGLPFABackingStore
    // allow; the window then copies no frame back into it
    bool swap_undefined;

    // the GL version to report, when not 4.6: Apple's legacy CGL contexts
    // said 2.1, and old apps take the paths that number leads them down
    int reported_major, reported_minor;

    // GL_KHR_parallel_shader_compile; compiles still finish before returning
    GLint max_shader_compiler_threads;

    GLMState    state;
    GLboolean   assert_on_error;
    // A shader that will not compile is reported through COMPILE_STATUS and
    // the info log, not as a GL error. Raised while a compile or link runs.
    GLuint      error_suppress;
    // MGL is writing a program's uniforms for itself (the compat built-ins):
    // a program whose last link failed takes them into the executable it
    // kept, which glProgramUniform* refuses
    GLuint      uniform_kept_write;
    // which glUniform* call is writing, so the type can be checked; zero for
    // the driver's own writes
    GLuint      uniform_setter;
    // the twin (wide_lines.c) MGL is writing the program's state onto: no
    // table holds it, so a lookup of its name finds it only from here
    struct Program_t *twin_in_hand;
    // the same for the program a separate-program pipeline draws with
    // (pipeline_draw.c), while the pipeline draws or writes it
    struct Program_t *pipeline_in_hand;

    PixelFormat pixel_format;
    PixelFormat depth_format;
    PixelFormat stencil_format;

    BufferData  *temp_element_buffer;

    // counts GPU work as it is recorded; idle_epoch is the count when the GPU
    // was last known to be done with all of it
    uint64_t    gpu_epoch;
    uint64_t    idle_epoch;
    // names this context in MGLBufferBusy.owner; 0 until first needed
    uint64_t    busy_id;
    // draws and dispatches recorded since the current command buffer was last
    // committed; a framebuffer switch commits once this reaches MGL_COMMIT_WORK_BUDGET
    uint32_t    work_since_commit;
    // this context has made an RGB32 buffer texture, whose copy the CPU takes
    // from the buffer: a texel-fetch barrier has to wait for shader writes
    bool        rgb32_copy_live;
    // MGL_TEST_POISON_TEX_PARAMS (MGLset): what a shader reads past the
    // texture parameters it was sent is 0xFF, not whatever Metal left there
    bool        test_poison_tex_params;
    // MGL_TEST_SHOWN_TEXTURE (MGLset): a texture each frame shown is also
    // drawn into, as into the window's drawable, which nothing can read
    GLuint      test_shown_texture;
    // MGL_TEST_UPSCALER_FAILS (MGLset): 1, MetalFX is taken to be missing;
    // 2, making a spatial scaler fails; the paths a machine with MetalFX
    // never takes
    GLuint      test_upscaler_fails;
    // MGL_TEST_FAIL_COMPLETIONS (MGLset): how many of the next command
    // buffers committed are reported complete with an error, the way the
    // system reports one it killed for hanging the GPU
    uint32_t    test_fail_completions;
    // MGL_TEST_PAGE_CHECKS_OFF (MGLset): pageCheckStages: answers none,
    // the wrong choice the page-check tests must catch
    bool        test_page_checks_off;
    // MGL_TEST_TEX_WRAP_OFF (MGLset): no sampled slot needs the texture
    // wrapper, the wrong choice the wrapper tests must catch
    bool        test_tex_wrap_off;
    // MGL_TEST_HOLD_FRAMES (MGLset, from any thread): while nonzero, the
    // completion handler of a swap's frame waits, so the frame keeps its
    // MGL_FRAME_LATENCY slot; read on Metal's completion thread
    uint32_t    test_hold_frames;
    // MGL_TEST_FAIL_COMPLETION_CODE (MGLset): the MTLCommandBufferError they
    // report; 4 (ignored) also leaves out the fence signals they carry, as a
    // buffer the system ignores never signals
    uint32_t    test_fail_code;
    // MGL_TEST_FAIL_FN_VARIANTS (MGLset): functionFor:macros: takes every
    // variant compile as failed, with a compiler error (1, remembered) or an
    // internal error (2, tried again up to MGL_FN_VARIANT_TRIES times)
    uint32_t    test_fail_fn_variants;
    // A buffer's CPU copy can lag its Metal storage until idle_epoch reaches
    // this: the gpu_epoch of the last staged write, or UINT64_MAX once a
    // shader may write a buffer. Draws skip mglSyncCPUReadsForDraw below it.
    // UINT64_MAX in every context of a group of two or more, where another
    // context can stage a write or make a buffer shader-writable.
    uint64_t    cpu_lag_epoch;
    // In a share group that has had two contexts at once: binds stamp what
    // they bind (mglNoteBind). Kept here, in memory only this context's
    // thread touches per bind, rather than read from the share group.
    bool        bind_stamps;

    struct {
        GLuint pipelines_built;
        GLuint pipeline_lookups;
        // The CPU blocking on the GPU: every waitUntilCompleted on a command
        // buffer not yet complete, a wait for other queues' uploads, a
        // queue drain, and a GPU-time read that waits for handlers. A new
        // blocking wait counts here, or is added to this list of ones that
        // deliberately do not, with the reason:
        // - glClientWaitSync (mtlSyncWait): the application asked to wait;
        // - nextDrawable: the display's frame pacing, paid by every
        //   windowed frame, not work the driver chose to wait for;
        // - contextGone's wait for completion handlers, after its own
        //   counted wait: the context and its counters are being freed;
        // - waitForLandings: another thread's CPU copy of a deferred read,
        //   whose own GPU wait counts in that thread's context;
        // - the MGL_GPU_REPORT write at exit: no context is left to count in.
        GLuint gpu_waits;
        GLuint render_passes;
        GLuint buffer_rebinds;
        GLuint cpu_expansions;
        GLuint program_rebuilds;
        GLuint attrib_conversions;
        GLuint frames_presented;
        GLuint samplers_built;
        GLuint buffers_made;
        GLuint staged_buffer_writes;
        GLuint direct_buffer_writes;
        GLuint commits;
        GLuint clear_passes;
        GLuint buffer_sets;
        GLuint buffer_offset_sets;
        GLuint uniform_remaps;
        GLuint uniform_chunks;
        GLuint texture_sets;
        GLuint pipeline_reuses;
        GLuint encoder_state_sets;
        GLuint back_buffer_restores;
        GLuint draw_buffers_made;
        GLuint texture_refills;
        GLuint restart_indices_scanned;
        GLuint gs_index_lists;
        GLuint gpu_union_ns;        // low 32 bits, filled in by MGLget from the renderer
        GLuint frames_upscaled;
        GLuint upscalers_made;
        GLuint invalidated_loads;
        GLuint queue_resets;
        GLuint ignored_queue_commits;
        GLuint atomic_orderings;
        GLuint fn_variant_compiles;
        GLuint image_buffer_stand_ins;  // kept for reuse now (imageBufferStandIn:)
        GLuint coverage_swaps;
        GLuint frames_in_flight_max;    // the most swapped frames on the GPU at once (takeFrameSlot)
        GLuint frame_latency_waits;     // swaps that waited for a frame slot
    } stats;


    void (* error_func)(GLMContext ctx, const char *func, GLenum type);

    // (at the end, where they move none of the fields a draw reads)
    // The storage of the uniforms the driver writes at draw time, indexed by
    // a program's driver_ids less one: this context's own, shared by every
    // program it draws (each writes them before it draws), so a value is
    // written once, not once per program, and never into storage another
    // context is drawing from. Made with the context (mglMakeDriverStore),
    // MGL_DRIVER_STORE_FIRST slots, and grown for the uniforms past them.
    struct Buffer_t **driver_store;
    GLuint driver_store_count;
    // what was last written there; a bit per uniform says the value below is
    // what the storage holds (driverUniformWrite, uniforms.c)
    struct {
        GLuint valid;
        GLint num_samples, indexed, sample_mask_off, alpha_func;
        GLfloat depth_range[3], alpha_ref;
    } driver_cache;
    // the compatibility built-ins' values last written to driver_store,
    // allocated at the first draw that writes one (compat_ff.c)
    void *compat_written;
} GLMContextRec;

// GL 4.6 5.3.3 rule 4: binding an object, or a framebuffer it is attached to
// (5.3.2: re-binding a container re-attaches what it holds), makes what
// another context of the share group changed in it visible. Such a bind
// stamps the object from one clock for the whole process, so stamps compare
// across the contexts that share a texture; a waiting invalidation spares an
// attachment stamped after it was made. Only in a share group that has had a
// second context (ctx->bind_stamps): before that there is no other context's
// change to show, so a context on its own keeps its invalidations whatever it
// binds. A test and a store per bind call, nothing per draw. Stamps are
// stored and read as relaxed atomics: two threads may bind one texture.
extern GLuint64 mgl_bind_clock;

static inline GLuint64 mglBindClockNow(void)
{
    return __atomic_load_n(&mgl_bind_clock, __ATOMIC_RELAXED);
}

static inline void mglNoteBind(GLMContext ctx, GLuint64 *bound_at)
{
    if (__atomic_load_n(&ctx->bind_stamps, __ATOMIC_RELAXED))
        __atomic_store_n(bound_at, __atomic_add_fetch(&mgl_bind_clock, 1, __ATOMIC_RELAXED), __ATOMIC_RELAXED);
}

static inline GLuint64 mglBoundAt(const GLuint64 *bound_at)
{
    return __atomic_load_n(bound_at, __ATOMIC_RELAXED);
}


GLMContext createGLMContext(GLenum format, GLenum type,
                            GLenum depth_format, GLenum depth_type,
                            GLenum stencil_format, GLenum stencil_type);
GLMContext createGLMContextShared(GLenum format, GLenum type,
                                  GLenum depth_format, GLenum depth_type,
                                  GLenum stencil_format, GLenum stencil_type,
                                  GLMContext share);
GLMContext createGLMContextProfile(GLenum format, GLenum type,
                                   GLenum depth_format, GLenum depth_type,
                                   GLenum stencil_format, GLenum stencil_type,
                                   GLMContext share, GLbitfield profile);

// share_group.c
void mglFreeHeldObjects(GLMContext ctx);
void mglSweepHeldObjects(GLMContext ctx);
bool mglHoldIfUsedElsewhere(GLMContext ctx, GLenum type, void *obj);

// fence.c, and the Metal side in MGLRenderer.m
void mglReleaseSync(GLMContext ctx, Sync *sync);
bool mtlSyncSignaled(Sync *sync);
bool mtlSyncWait(Sync *sync, uint64_t timeout_ns);
void mtlServerWaitSync(GLMContext ctx, Sync *sync);
void mtlSyncRelease(Sync *sync);

void mgl_lazy_init(void);

void MGLsetCurrentContext(GLMContext ctx);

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

// One side of the default framebuffer of ctx's window for a window side of n
// pixels: n, or less under MGL_RENDER_SCALE (MGLenableRenderScale)
int mglRenderScaled(GLMContext ctx, int n);

// MGL_STAT_GPU_UNION_NS had this value when it was published (78d6b4d); a
// stat added before it would make programs built since read another counter
#ifdef __cplusplus
static_assert(MGL_STAT_GS_INDEX_LISTS == 34 && MGL_STAT_RESERVED_0 == 35 && MGL_STAT_GPU_UNION_NS == 36,
              "the MGL_STAT_* values are published: add new ones at the end");
#else
_Static_assert(MGL_STAT_GS_INDEX_LISTS == 34 && MGL_STAT_RESERVED_0 == 35 && MGL_STAT_GPU_UNION_NS == 36,
               "the MGL_STAT_* values are published: add new ones at the end");
#endif


#define MGL_CONTEXT_ES_PROFILE_BIT 0x00000004

#ifdef __cplusplus
extern "C" {
#endif

GLuint sizeForFormatType(GLenum format, GLenum type);
GLuint bicountForFormatType(GLenum format, GLenum type, GLenum component);
GLMContext MGLgetCurrentContext(void);
void MGLget(GLMContext ctx, GLenum param, GLuint *data);
bool pixelConvertToInternalFormat(GLMContext ctx, GLenum internalformat, GLenum format, GLenum type, const void *src, void *dst, size_t len);

bool createTextureLevel(GLMContext ctx, Texture *tex, GLuint face, GLint level, GLboolean is_array, GLint internalformat, GLsizei width, GLsizei height, GLsizei depth, GLenum format, GLenum type, void *pixels, GLboolean proxy);


#ifdef __cplusplus
};
#endif

#endif /* glm_context_h */

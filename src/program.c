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
 * program.c
 * MGL
 *
 */

#include <ctype.h>
#include <stdio.h>
#include <string.h>
#include <CoreFoundation/CoreFoundation.h>
#include <glslang_c_interface.h>
#include <glslang_c_shader_types.h>
#include "spirv-tools/libspirv.h"
#include "spirv_cross_c.h"
#include "spirv.h"

#include <stdlib.h>
#include <pthread.h>
#include "glm_context.h"
#include "mgl_es.h"

// in mgl_spirv_opt.cpp -- folds called functions into their callers
extern bool mglInlineSpirv(const unsigned int *words, size_t count,
                           unsigned int **out_words, size_t *out_count);
extern int mglCountAtomicCounters(const unsigned int *words, size_t count);
static void assignPipeLocations(Program *ptr, spvc_compiler compiler, int stage);
// the descriptor set MGL's own storage blocks live in
#define MGL_INTERNAL_SET 2

// SPIRV-Cross's FP64Mode: 2 is three floats a double (about 72 bits), 1 is two
// (about 48). Only a build that asks for it gets the faster, shorter one.
#ifndef MGL_FP64_MODE
#define MGL_FP64_MODE 2
#endif

// in mgl_spirv_opt.cpp -- moves atomic counters into buffer blocks
extern int mglLowerAtomicCounters(const unsigned int *words, size_t count,
                                  unsigned int **out_words, size_t *out_count,
                                  unsigned int *block_ids, unsigned int *block_bindings,
                                  int max_blocks);
extern bool mglPatchGsPassthroughBuiltins(unsigned int *words, size_t count, uint32_t prim_location);
extern bool mglPatchFsPrimitiveId(unsigned int *words, size_t count, uint32_t location);
extern bool mglZeroBaseInstance(const unsigned int *words, size_t count,
                                unsigned int **out_words, size_t *out_count);
extern int mglMergeAliasedInputs(const unsigned int *words, size_t count, const char *const *bind_names,
                                 const unsigned int *bind_locs, int nbinds, unsigned int **out_words,
                                 size_t *out_count, char **removed, char **kept, int max_pairs);
#include "shaders.h"
#include "buffers.h"
#include "mgl_log.h"
#include "mgl.h"
#include "shader_cache.h"

// A block declared in two stages is one block to GL. Shared with uniforms.c's
// enumeration so a member's block index matches the block queries.
bool programResourceSeenEarlier(Program *ptr, int res_type, int stage, GLuint b)
{
    const char *name = ptr->spirv_resources_list[stage][res_type].list[b].name;

    if (!name)
        return false;

    for (int prev = _VERTEX_SHADER; prev <= stage; prev++)
    {
        SpirvResourceList *list = &ptr->spirv_resources_list[prev][res_type];
        GLuint limit = (prev == stage) ? b : list->count;

        for (GLuint k = 0; k < limit; k++)
            if (list->list[k].name && !strcmp(list->list[k].name, name))
                return true;
    }

    return false;
}

bool programBlockSeenEarlier(Program *ptr, int stage, GLuint b)
{
    return programResourceSeenEarlier(ptr, SPVC_RESOURCE_TYPE_UNIFORM_BUFFER, stage, b);
}


// Program Pipeline management
ProgramPipeline *newProgramPipeline(GLMContext ctx, GLuint pipeline)
{
    ProgramPipeline *ptr;

    ptr = (ProgramPipeline *)malloc(sizeof(ProgramPipeline));

    if (ptr == NULL)
    {
        MGL_ERR("MGL Error: %s: out of memory allocating a ProgramPipeline\n", __FUNCTION__);
        ERROR_RETURN_VALUE(GL_OUT_OF_MEMORY, NULL);
    }

    bzero(ptr, sizeof(ProgramPipeline));
    ptr->name = pipeline;

    return ptr;
}

ProgramPipeline *findProgramPipeline(GLMContext ctx, GLuint pipeline)
{
    return (ProgramPipeline *)searchHashTable(&STATE(program_pipeline_table), pipeline);
}

ProgramPipeline *getProgramPipeline(GLMContext ctx, GLuint pipeline)
{
    ProgramPipeline *ptr = findProgramPipeline(ctx, pipeline);

    if (!ptr)
    {
        ptr = newProgramPipeline(ctx, pipeline);
        insertHashElement(&STATE(program_pipeline_table), pipeline, ptr);
    }

    return ptr;
}

// Transform Feedback management
TransformFeedback *newTransformFeedback(GLMContext ctx, GLuint name)
{
    TransformFeedback *ptr;

    ptr = (TransformFeedback *)malloc(sizeof(TransformFeedback));

    if (ptr == NULL)
    {
        MGL_ERR("MGL Error: %s: out of memory allocating a TransformFeedback\n", __FUNCTION__);
        ERROR_RETURN_VALUE(GL_OUT_OF_MEMORY, NULL);
    }

    bzero(ptr, sizeof(TransformFeedback));
    ptr->name = name;
    ptr->target = GL_TRANSFORM_FEEDBACK;
    ptr->active = GL_FALSE;
    ptr->paused = GL_FALSE;
    ptr->primitive_mode = GL_NONE;

    return ptr;
}

TransformFeedback *findTransformFeedback(GLMContext ctx, GLuint name)
{
    return (TransformFeedback *)searchHashTable(&STATE(transform_feedback_table), name);
}

TransformFeedback *getTransformFeedback(GLMContext ctx, GLuint name)
{
    TransformFeedback *ptr = findTransformFeedback(ctx, name);

    if (!ptr)
    {
        ptr = newTransformFeedback(ctx, name);
        insertHashElement(&STATE(transform_feedback_table), name, ptr);
    }

    return ptr;
}

extern __thread GLMContext _ctx;
Program *findProgram(GLMContext ctx, GLuint program);

// For tests: the MSL a linked program's fragment stage was translated to, in
// the current context; NULL when it has none
const char *mglProgramFragmentMSL(GLuint program)
{
    GLMContext ctx = _ctx;
    Program *p = ctx ? findProgram(ctx, program) : NULL;

    return p ? p->spirv[_FRAGMENT_SHADER].msl_str : NULL;
}

Program *newProgram(GLMContext ctx, GLuint program)
{
    Program *ptr;

    ptr = (Program *)malloc(sizeof(Program));

    if (ptr == NULL)
    {
        MGL_ERR("MGL Error: %s: out of memory allocating a Program\n", __FUNCTION__);
        ERROR_RETURN_VALUE(GL_OUT_OF_MEMORY, NULL);
    }

    bzero(ptr, sizeof(Program));

    ptr->name = program;

    return ptr;
}

// The program table's lock, which a share group has from its second context
// on. A program may be current, or a pipeline stage, in contexts on several
// threads, and one replaced by a relink in use (publishRelink) is freed by
// whichever of them lets go last: every change to a program's refcount or
// pipeline_refs, and the free when the last reference goes, is made under it.
// A context on its own has no lock to take.
// The lock is read once per call and the caller unlocks the one it took: a
// second context joining the group in between sets it, and a call that began
// alone must not unlock a lock it never held.
static pthread_mutex_t *programsLock(GLMContext ctx)
{
    pthread_mutex_t *lock = ctx->state.share ? SHARED(program_table).lock : NULL;

    if (lock)
        pthread_mutex_lock(lock);

    return lock;
}

static void programsUnlock(pthread_mutex_t *held)
{
    if (held)
        pthread_mutex_unlock(held);
}

static void setPipelineStage(GLMContext ctx, ProgramPipeline *pp, int stage, Program *p);
static void setPipelineActive(GLMContext ctx, ProgramPipeline *pp, Program *p);
static bool pipelineSuperseded(const ProgramPipeline *pp);
static void followPipelineRelinks(GLMContext ctx, ProgramPipeline *pp);

Program *findProgram(GLMContext ctx, GLuint program);

// both find the programs MGL keeps out of the tables while it is writing them
// (findProgram), whose state is written through their names
Program *getProgram(GLMContext ctx, GLuint program)
{
    Program *ptr;

    ptr = findProgram(ctx, program);

    if (!ptr)
    {
        ptr = newProgram(ctx, program);

        insertHashElement(&SHARED(program_table), program, ptr);
    }

    return ptr;
}

int isProgram(GLMContext ctx, GLuint program)
{
    Program *ptr;

    ptr = findProgram(ctx, program);

    if (ptr)
        return 1;

    return 0;
}

Program *findProgram(GLMContext ctx, GLuint program)
{
    Program *ptr;

    if (ctx->twin_in_hand && ctx->twin_in_hand->name == program)
        return ctx->twin_in_hand;

    if (ctx->pipeline_in_hand && ctx->pipeline_in_hand->name == program)
        return ctx->pipeline_in_hand;

    ptr = (Program *)searchHashTable(&SHARED(program_table), program);

    return ptr;
}

Shader *findShader(GLMContext ctx, GLuint shader);

GLenum mglProgramNameError(GLMContext ctx, GLuint name)
{
    return findShader(ctx, name) ? GL_INVALID_OPERATION : GL_INVALID_VALUE;
}

GLenum mglShaderNameError(GLMContext ctx, GLuint name)
{
    return findProgram(ctx, name) ? GL_INVALID_OPERATION : GL_INVALID_VALUE;
}

GLuint mglCreateProgram(GLMContext ctx)
{
    GLuint program;

    program = getNewName(&SHARED(program_table));

    getProgram(ctx, program);

    return program;
}

static void freeSyntheticGeometry(Program *pptr);

void mglDropPipelineProgram(GLMContext ctx, ProgramPipeline *pp);

// A reflected resource list and what each entry owns. Every parse of a stage
// builds its lists again, so this runs before each rebuild as well as at the end.
static void freeResourceList(SpirvResourceList *l)
{
    if (l->list)
    {
        for (GLuint k = 0; k < l->count; k++)
        {
            free((void *)l->list[k].name);
            free(l->list[k].element_binding);
            free(l->list[k].element_unit);
        }

        free(l->list);
    }

    l->list = NULL;
    l->count = 0;
}

static void freeGlslCopies(glslang_shader_t *copies[_MAX_SHADER_TYPES][1 + MGL_STAGE_EXTRA_UNITS]);

// Everything one stage's link left in the program: its SPIR-V and MSL, its
// Metal objects, what reflection found in it, and its subroutines
static void freeStageLink(Program *ptr, int i)
{
    mglFreeSubroutineInfo(&ptr->subroutines[i]);
    free(ptr->subroutine_values[i]);
    ptr->subroutine_values[i] = NULL;

    free(ptr->spirv[i].ir);
    free(ptr->spirv[i].msl_str);
    free(ptr->spirv[i].entry_point);

    if (ptr->spirv[i].mtl_function)
        CFRelease(ptr->spirv[i].mtl_function);
    if (ptr->spirv[i].mtl_compute_pipeline)
        CFRelease(ptr->spirv[i].mtl_compute_pipeline);
    if (ptr->spirv[i].mtl_library)
        CFRelease(ptr->spirv[i].mtl_library);

    memset(&ptr->spirv[i], 0, sizeof(ptr->spirv[i]));

    for (int j = 0; j < MAX_SPVC_RESOURCE_TYPES; j++)
        freeResourceList(&ptr->spirv_resources_list[i][j]);

    freeResourceList(&ptr->block_uniforms[i]);
}

static void freeDeletedProgram(GLMContext ctx, Program *ptr);

// THE RULE for every holder of a Program pointer that moves from one struct
// to another (glUseProgram, a pipeline's stages and active program, the
// follow at flush, finish and swap, a relink's own context, teardown): take
// the new reference BEFORE letting go of the old one. Letting go can free the
// old struct, and a superseded struct holds its successor, so the new struct
// can go with it if it is taken second: glUseProgram of a program relinked
// and deleted in another context freed the struct it then made current.
// Under the program lock.
static void moveProgramRef(GLMContext ctx, Program **holder, Program *p)
{
    Program *old = *holder;

    if (old == p)
        return;

    if (p)
        p->refcount++;

    *holder = p;

    if (old && --old->refcount == 0 && old->delete_status)
        freeDeletedProgram(ctx, old);
}

void mglFreeProgram(GLMContext ctx, Program *ptr)
{
    // a struct a relink replaced lets go of the one that replaced it, which
    // goes too, with its name, if the program was deleted meanwhile; it
    // leaves that one's list of the structs it replaced first
    Program *successor = ptr->successor;

    ptr->successor = NULL;
    if (successor)
    {
        Program **at = &successor->replaced;

        while (*at && *at != ptr)
            at = &(*at)->replaced_next;
        if (*at)
            *at = ptr->replaced_next;
        ptr->replaced_next = NULL;
    }
    if (successor && --successor->refcount == 0 && successor->delete_status)
        freeDeletedProgram(ctx, successor);

    freeResourceList(&ptr->atomic_uniforms);

#ifdef MGL_COMPAT_CONTEXTS
    mglCompatForgetBuiltins(ptr);
#endif

    if (ptr->linked_glsl_program)
    {
        glslang_program_delete(ptr->linked_glsl_program);
        ptr->linked_glsl_program = NULL;
    }

    // after the program that borrows them
    freeGlslCopies(ptr->kept_glsl);
    freeGlslCopies(ptr->link_glsl);

    if (ptr->mtl_data)
    {
        ctx->mtl_funcs.mtlDeleteMTLObj(ctx, ptr->mtl_data);
    }

    for (int s = 0; s < _MAX_SHADER_TYPES; s++)
    {
        free(ptr->stage_src[s]);
        free(ptr->stage_pp_src[s]);
        for (int k = 0; k < MGL_STAGE_EXTRA_UNITS; k++)
            free(ptr->unit_src[s][k]);
    }

    free(ptr->log);
    ptr->log = NULL;

    // the buffers plain uniforms keep their values in, one a uniform, at its
    // first location
    for (int l = 0; l < MAX_UNIFORM_LOCATIONS; l++)
    {
        Buffer *buf = ptr->uniform_constants.buf[l];

        if (buf == NULL)
            continue;

        ptr->uniform_constants.buf[l] = NULL;
        mglReleaseBufferStorage(ctx, buf);
        free(buf);
    }

    mglDropTwins(ctx, ptr);
    free(ptr->wide_line_gs);
    ptr->wide_line_gs = NULL;
    free(ptr->driver_ids);
    ptr->driver_ids = NULL;

    // no pipeline may go on pointing at it
    for (size_t k = 0; k < STATE(program_pipeline_table).size; k++)
    {
        ProgramPipeline *pp = (ProgramPipeline *)STATE(program_pipeline_table).keys[k].data;
        bool used = false;

        if (pp == NULL)
            continue;

        for (int s = 0; s < _MAX_SHADER_TYPES; s++)
            if (pp->stage_programs[s] == ptr)
            {
                pp->stage_programs[s] = NULL;
                used = true;
            }

        if (pp->active == ptr)
            pp->active = NULL;

        if (pp->merged == ptr)
            pp->merged = NULL;
        else if (used)
            mglDropPipelineProgram(ctx, pp);
    }

    // what the geometry, subroutine and transform feedback rewrites left here
    mglFreeGeometryInfo(&ptr->geom);
    mglFreeCaptureInfo(&ptr->xfb);
    mglFreeResourceTable(&ptr->resources);
    freeSyntheticGeometry(ptr);

    mglFreeOpaqueViews(ptr);
    mglForgetUniformSlots(ptr);

    for (GLint i = 0; i < ptr->attrib_bind_count; i++)
        free(ptr->attrib_binds[i].name);

    for (GLint i = 0; i < ptr->frag_bind_count; i++)
        free(ptr->frag_binds[i].name);

    ptr->attrib_bind_count = ptr->frag_bind_count = 0;

    free(ptr->gs_passthrough.ir);
    free(ptr->gs_passthrough.msl_str);
    free(ptr->gs_passthrough.entry_point);

    if (ptr->gs_passthrough.mtl_function)
        CFRelease(ptr->gs_passthrough.mtl_function);

    if (ptr->gs_passthrough.mtl_library)
        CFRelease(ptr->gs_passthrough.mtl_library);

    memset(&ptr->gs_passthrough, 0, sizeof(ptr->gs_passthrough));

    ptr->cull.count = 0;

    {
        Spirv *variant[] = { &ptr->vs_raster, &ptr->vs_noraster, &ptr->fs_sample_rate, &ptr->fs_both };

        for (int c = 0; c < 4; c++)
        {
            free(variant[c]->ir);
            free(variant[c]->msl_str);
            free(variant[c]->entry_point);

            if (variant[c]->mtl_function)
                CFRelease(variant[c]->mtl_function);

            if (variant[c]->mtl_library)
                CFRelease(variant[c]->mtl_library);

            memset(variant[c], 0, sizeof(*variant[c]));
        }
    }

    for (GLsizei i = 0; i < ptr->xfb_varying_count; i++)
        free(ptr->xfb_varyings[i]);

    free(ptr->xfb_varyings);
    ptr->xfb_varyings = NULL;
    ptr->xfb_varying_count = 0;

    for (GLsizei i = 0; i < ptr->linked_xfb_count; i++)
        free(ptr->linked_xfb_varyings[i]);
    free(ptr->linked_xfb_varyings);
    ptr->linked_xfb_varyings = NULL;
    ptr->linked_xfb_count = 0;

    for(int i=0; i<_MAX_SHADER_TYPES; i++)
    {
        freeStageLink(ptr, i);

        for (int k = -1; k < MGL_STAGE_EXTRA_UNITS; k++)
        {
            Shader *sptr = k < 0 ? ptr->shader_slots[i] : ptr->also_attached[i][k];

            if (sptr == NULL)
                continue;

            sptr->refcount--;
            if (sptr->refcount == 0 && sptr->delete_status)
            {
                // a shader MGL made for a twin left the table when the twin
                // linked, and its name may be someone else's by now
                if (findShader(ctx, sptr->name) == sptr)
                {
                    mglRemoveShaderName(ctx, sptr->name);
                    mglForgetObjectLabel(ctx, GL_SHADER, sptr->name, NULL);
                }
                mglFreeShader(ctx, sptr);
            }
        }
    }

    free(ptr);
}

// The last user of a deleted program has let go: its name goes too.
static void freeDeletedProgram(GLMContext ctx, Program *ptr)
{
    if (findProgram(ctx, ptr->name) == ptr)
    {
        deleteHashElement(&SHARED(program_table), ptr->name);
        mglForgetObjectLabel(ctx, GL_PROGRAM, ptr->name, NULL);
    }

    mglFreeProgram(ctx, ptr);
}

static void deleteProgramLocked(GLMContext ctx, GLuint program);

void mglDeleteProgram(GLMContext ctx, GLuint program)
{
    pthread_mutex_t *held = programsLock(ctx);
    deleteProgramLocked(ctx, program);
    programsUnlock(held);
}

static void deleteProgramLocked(GLMContext ctx, GLuint program)
{
    Program *ptr;

    ptr = findProgram(ctx, program);

    if (!ptr)
    {
        // 0 is silently ignored, any other unknown name is an error
        if (program != 0)
            ERROR_RETURN(mglProgramNameError(ctx, program));

        return;
    }

    // A program still in use is only flagged: its name stays valid, and
    // glIsProgram says yes, until nothing uses it any more.
    ptr->delete_status = GL_TRUE;

    if (ptr->refcount == 0)
        freeDeletedProgram(ctx, ptr);
}

GLboolean mglIsProgram(GLMContext ctx, GLuint program)
{
    if (isProgram(ctx, program))
        return GL_TRUE;

    return GL_FALSE;
}

static bool shaderAttached(Program *pptr, Shader *sptr)
{
    int t = sptr->glm_type;

    if (pptr->shader_slots[t] == sptr)
        return true;

    for (int k = 0; k < MGL_STAGE_EXTRA_UNITS; k++)
        if (pptr->also_attached[t][k] == sptr)
            return true;

    return false;
}

// whether the source defines main, as a word followed by "("
static bool shaderHasMain(const Shader *sh)
{
    const char *src = sh->src;

    for (const char *p = src; p && (p = strstr(p, "main")) != NULL; p += 4)
    {
        const char *q = p + 4;

        if (p > src && (isalnum((unsigned char)p[-1]) || p[-1] == '_'))
            continue;

        while (*q == ' ' || *q == '\t' || *q == '\n' || *q == '\r')
            q++;

        if (*q == '(')
            return true;
    }

    return src == NULL;
}

void mglAttachShader(GLMContext ctx, GLuint program, GLuint shader)
{
    Program *pptr = findProgram(ctx, program);
    Shader *sptr;
    GLuint index;

    ERROR_CHECK_RETURN(pptr, mglProgramNameError(ctx, program));

    sptr = findShader(ctx, shader);

    ERROR_CHECK_RETURN(sptr, mglShaderNameError(ctx, shader));

    index = sptr->glm_type;

    ERROR_CHECK_RETURN(!shaderAttached(pptr, sptr), GL_INVALID_OPERATION);

    // A stage can be several compilation units. The one with main sits in the
    // slot, where the source rewrites look; the others are linked beside it.
    if (pptr->shader_slots[index] == NULL)
    {
        pptr->shader_slots[index] = sptr;
    }
    else
    {
        int k = 0;

        while (k < MGL_STAGE_EXTRA_UNITS && pptr->also_attached[index][k])
            k++;

        ERROR_CHECK_RETURN(k < MGL_STAGE_EXTRA_UNITS, GL_OUT_OF_MEMORY);

        if (shaderHasMain(sptr))
        {
            pptr->also_attached[index][k] = pptr->shader_slots[index];
            pptr->shader_slots[index] = sptr;
        }
        else
            pptr->also_attached[index][k] = sptr;
    }

    sptr->refcount++;

    // nothing more: attaching changes neither the link status nor the
    // executable (GL 4.6 7.3), and marking the program would have the next
    // context to draw with it rebuild the Metal functions other contexts of
    // the share group may be drawing with
}

void mglDetachShader(GLMContext ctx, GLuint program, GLuint shader)
{
    Program *pptr;
    Shader *sptr;
    GLuint index;

    pptr = findProgram(ctx, program);

    ERROR_CHECK_RETURN(pptr, mglProgramNameError(ctx, program));

    sptr = findShader(ctx, shader);

    if (!sptr)
    {
        // If not found in hash table, check if it is attached to the program
        for (int i=0; i<_MAX_SHADER_TYPES; i++) {
            if (pptr->shader_slots[i] && pptr->shader_slots[i]->name == shader) {
                sptr = pptr->shader_slots[i];
                break;
            }
        }
    }

    ERROR_CHECK_RETURN(sptr, mglShaderNameError(ctx, shader));
    ERROR_CHECK_RETURN(shaderAttached(pptr, sptr), GL_INVALID_OPERATION);

    index = sptr->glm_type;

    {
        int k = 0;

        while (k < MGL_STAGE_EXTRA_UNITS && pptr->also_attached[index][k] != sptr)
            k++;

        if (k < MGL_STAGE_EXTRA_UNITS)
        {
            for (; k + 1 < MGL_STAGE_EXTRA_UNITS; k++)
                pptr->also_attached[index][k] = pptr->also_attached[index][k + 1];

            pptr->also_attached[index][MGL_STAGE_EXTRA_UNITS - 1] = NULL;
        }
        else if (pptr->shader_slots[index] == sptr)
        {
            // another unit takes the slot, one with main if there is one
            int pick = 0;

            for (int j = 0; j < MGL_STAGE_EXTRA_UNITS && pptr->also_attached[index][j]; j++)
                if (shaderHasMain(pptr->also_attached[index][j]))
                    pick = j;

            pptr->shader_slots[index] = pptr->also_attached[index][pick];

            for (int j = pick; j + 1 < MGL_STAGE_EXTRA_UNITS; j++)
                pptr->also_attached[index][j] = pptr->also_attached[index][j + 1];

            pptr->also_attached[index][MGL_STAGE_EXTRA_UNITS - 1] = NULL;
        }
        else
        {
            return;
        }
    }

    sptr->refcount--;
    
    if (sptr->refcount == 0 && sptr->delete_status)
    {
        mglRemoveShaderName(ctx, sptr->name);
        mglForgetObjectLabel(ctx, GL_SHADER, sptr->name, NULL);
        mglFreeShader(ctx, sptr);
    }

    // nor detaching (GL 4.6 7.3); see mglAttachShader
}

void error_callback(void *userdata, const char *error)
{
    // SPIRV-Cross always hands us a message; print nothing rather than crash
    if (error)
        DEBUG_PRINT("parseSPIRVShader error:%s\n", error);
}


static_assert(_VERTEX_SHADER == GLSLANG_STAGE_VERTEX, "_VERTEX_SHADER == GLSLANG_STAGE_VERTEX failed");
static_assert(_TESS_CONTROL_SHADER == GLSLANG_STAGE_TESSCONTROL, "_TESS_CONTROL_SHADER == GLSLANG_STAGE_TESSCONTROL failed");
static_assert(_TESS_EVALUATION_SHADER == GLSLANG_STAGE_TESSEVALUATION, "_TESS_EVALUATION_SHADER == GLSLANG_STAGE_TESSEVALUATION failed");
static_assert(_GEOMETRY_SHADER == GLSLANG_STAGE_GEOMETRY, "_GEOMETRY_SHADER == GLSLANG_STAGE_GEOMETRY failed");
static_assert(_FRAGMENT_SHADER == GLSLANG_STAGE_FRAGMENT, "_FRAGMENT_SHADER == GLSLANG_STAGE_FRAGMENT failed");
static_assert(_COMPUTE_SHADER == GLSLANG_STAGE_COMPUTE, "_COMPUTE_SHADER == GLSLANG_STAGE_COMPUTE failed");

glslang_shader_t *mglCopyShaderForLink(GLMContext ctx, Shader *ptr);
glslang_shader_t *mglShaderTree(GLMContext ctx, Shader *sh);
const char *mglShaderPreprocessed(Shader *sh);
bool mglShaderCompiled(Shader *sh);
extern __thread GLMContext _ctx;

// The tree a stage's unit k links from: this link's copy, else the copy the
// kept program was built from, else the shader object's own
static glslang_shader_t *stageGlsl(Program *pptr, int s, int k)
{
    Shader *sh = k == 0 ? pptr->shader_slots[s] : pptr->also_attached[s][k - 1];

    if (pptr->link_glsl[s][k])
        return pptr->link_glsl[s][k];

    if (pptr->kept_glsl[s][k])
        return pptr->kept_glsl[s][k];

    return mglShaderTree(_ctx, sh);
}

static void freeGlslCopies(glslang_shader_t *copies[_MAX_SHADER_TYPES][1 + MGL_STAGE_EXTRA_UNITS])
{
    for (int s = 0; s < _MAX_SHADER_TYPES; s++)
        for (int k = 0; k < 1 + MGL_STAGE_EXTRA_UNITS; k++)
        {
            if (copies[s][k])
                glslang_shader_delete(copies[s][k]);

            copies[s][k] = NULL;
        }
}

// Copies of every compiled shader the program links, for this link to map
static void copyShadersForLink(GLMContext ctx, Program *pptr)
{
    freeGlslCopies(pptr->link_glsl);

    for (int s = 0; s < _MAX_SHADER_TYPES; s++)
    {
        for (int k = 0; k < 1 + MGL_STAGE_EXTRA_UNITS; k++)
        {
            Shader *sh = k == 0 ? pptr->shader_slots[s] : pptr->also_attached[s][k - 1];

            if (mglShaderCompiled(sh))
                pptr->link_glsl[s][k] = mglCopyShaderForLink(ctx, sh);
        }
    }
}

bool addShadersToProgram(GLMContext ctx, Program *pptr, glslang_program_t *glsl_program)
{
    // add shaders
    for(int i=0;i<_MAX_SHADER_TYPES; i++)
    {
        Shader *ptr;

        ptr = pptr->shader_slots[i];

        // GL 4.6 7.3: every attached shader has to be compiled successfully.
        // A failed compile does not count what it compiled to before, and a
        // shader never compiled must not link the tree an earlier link of
        // this program kept for its stage (stageGlsl falls back to it).
        if (ptr && !mglShaderCompiled(ptr))
        {
            MGL_ERR("MGL Error: shader %d attached to program %d %s\n", ptr->name, pptr->name,
                    ptr->log ? "did not compile" : "was never compiled");

            return false;
        }

        if(ptr && stageGlsl(pptr, i, 0))
        {
            glslang_program_add_shader(glsl_program, stageGlsl(pptr, i, 0));

            for (int k = 0; k < MGL_STAGE_EXTRA_UNITS && pptr->also_attached[i][k]; k++)
            {
                Shader *unit = pptr->also_attached[i][k];

                if (!mglShaderCompiled(unit) || stageGlsl(pptr, i, k + 1) == NULL)
                    return false;

                glslang_program_add_shader(glsl_program, stageGlsl(pptr, i, k + 1));
            }
        }
        else if(ptr)
        {
            // attached but never compiled -- let the link report it
            MGL_ERR("MGL Error: shader %d attached to program %d never compiled\n", ptr->name, pptr->name);

            return false;
        }
    }

    return true;
}
// Sampler and image types, by dimension, arrayed-ness, depth and sample type.
// The GL type of a sampler or image uniform: its shape, whether it is an
// image, and whether it reads floats, signed or unsigned integers
static GLenum glSamplerTypeFromSpirv(spvc_compiler compiler, spvc_type type)
{
    enum { S_1D, S_1DA, S_2D, S_2DA, S_MS, S_MSA, S_3D, S_CUBE, S_CUBEA, S_RECT, S_BUF, S_COUNT };
    // [image][float, int, uint][shape]
    static const GLenum table[2][3][S_COUNT] = {
        {
            { GL_SAMPLER_1D, GL_SAMPLER_1D_ARRAY, GL_SAMPLER_2D, GL_SAMPLER_2D_ARRAY,
              GL_SAMPLER_2D_MULTISAMPLE, GL_SAMPLER_2D_MULTISAMPLE_ARRAY, GL_SAMPLER_3D,
              GL_SAMPLER_CUBE, GL_SAMPLER_CUBE_MAP_ARRAY, GL_SAMPLER_2D_RECT, GL_SAMPLER_BUFFER },
            { GL_INT_SAMPLER_1D, GL_INT_SAMPLER_1D_ARRAY, GL_INT_SAMPLER_2D, GL_INT_SAMPLER_2D_ARRAY,
              GL_INT_SAMPLER_2D_MULTISAMPLE, GL_INT_SAMPLER_2D_MULTISAMPLE_ARRAY, GL_INT_SAMPLER_3D,
              GL_INT_SAMPLER_CUBE, GL_INT_SAMPLER_CUBE_MAP_ARRAY, GL_INT_SAMPLER_2D_RECT, GL_INT_SAMPLER_BUFFER },
            { GL_UNSIGNED_INT_SAMPLER_1D, GL_UNSIGNED_INT_SAMPLER_1D_ARRAY, GL_UNSIGNED_INT_SAMPLER_2D,
              GL_UNSIGNED_INT_SAMPLER_2D_ARRAY, GL_UNSIGNED_INT_SAMPLER_2D_MULTISAMPLE,
              GL_UNSIGNED_INT_SAMPLER_2D_MULTISAMPLE_ARRAY, GL_UNSIGNED_INT_SAMPLER_3D,
              GL_UNSIGNED_INT_SAMPLER_CUBE, GL_UNSIGNED_INT_SAMPLER_CUBE_MAP_ARRAY,
              GL_UNSIGNED_INT_SAMPLER_2D_RECT, GL_UNSIGNED_INT_SAMPLER_BUFFER },
        },
        {
            { GL_IMAGE_1D, GL_IMAGE_1D_ARRAY, GL_IMAGE_2D, GL_IMAGE_2D_ARRAY,
              GL_IMAGE_2D_MULTISAMPLE, GL_IMAGE_2D_MULTISAMPLE_ARRAY, GL_IMAGE_3D,
              GL_IMAGE_CUBE, GL_IMAGE_CUBE_MAP_ARRAY, GL_IMAGE_2D_RECT, GL_IMAGE_BUFFER },
            { GL_INT_IMAGE_1D, GL_INT_IMAGE_1D_ARRAY, GL_INT_IMAGE_2D, GL_INT_IMAGE_2D_ARRAY,
              GL_INT_IMAGE_2D_MULTISAMPLE, GL_INT_IMAGE_2D_MULTISAMPLE_ARRAY, GL_INT_IMAGE_3D,
              GL_INT_IMAGE_CUBE, GL_INT_IMAGE_CUBE_MAP_ARRAY, GL_INT_IMAGE_2D_RECT, GL_INT_IMAGE_BUFFER },
            { GL_UNSIGNED_INT_IMAGE_1D, GL_UNSIGNED_INT_IMAGE_1D_ARRAY, GL_UNSIGNED_INT_IMAGE_2D,
              GL_UNSIGNED_INT_IMAGE_2D_ARRAY, GL_UNSIGNED_INT_IMAGE_2D_MULTISAMPLE,
              GL_UNSIGNED_INT_IMAGE_2D_MULTISAMPLE_ARRAY, GL_UNSIGNED_INT_IMAGE_3D,
              GL_UNSIGNED_INT_IMAGE_CUBE, GL_UNSIGNED_INT_IMAGE_CUBE_MAP_ARRAY,
              GL_UNSIGNED_INT_IMAGE_2D_RECT, GL_UNSIGNED_INT_IMAGE_BUFFER },
        },
    };

    SpvDim dim = spvc_type_get_image_dimension(type);
    spvc_bool arrayed = spvc_type_get_image_arrayed(type);
    spvc_bool ms = spvc_type_get_image_multisampled(type);
    spvc_bool depth = spvc_type_get_image_is_depth(type);
    spvc_bool image = spvc_type_get_image_is_storage(type);
    spvc_type sampled = spvc_compiler_get_type_handle(compiler, spvc_type_get_image_sampled_type(type));
    spvc_basetype base = sampled ? spvc_type_get_basetype(sampled) : SPVC_BASETYPE_FP32;
    int kind = base == SPVC_BASETYPE_INT32 ? 1 : base == SPVC_BASETYPE_UINT32 ? 2 : 0;
    int shape;

    // only a float sampler has a shadow form
    if (depth && !image && kind == 0)
    {
        switch (dim)
        {
            case SpvDim1D:   return arrayed ? GL_SAMPLER_1D_ARRAY_SHADOW : GL_SAMPLER_1D_SHADOW;
            case SpvDim2D:   if (!ms) return arrayed ? GL_SAMPLER_2D_ARRAY_SHADOW : GL_SAMPLER_2D_SHADOW; break;
            case SpvDimCube: return arrayed ? GL_SAMPLER_CUBE_MAP_ARRAY_SHADOW : GL_SAMPLER_CUBE_SHADOW;
            case SpvDimRect: return GL_SAMPLER_2D_RECT_SHADOW;
            default: break;
        }
    }

    switch (dim)
    {
        case SpvDim1D:     shape = arrayed ? S_1DA : S_1D; break;
        case SpvDim2D:     shape = ms ? (arrayed ? S_MSA : S_MS) : (arrayed ? S_2DA : S_2D); break;
        case SpvDim3D:     shape = S_3D; break;
        case SpvDimCube:   shape = arrayed ? S_CUBEA : S_CUBE; break;
        case SpvDimRect:   shape = S_RECT; break;
        case SpvDimBuffer: shape = S_BUF; break;
        default:           return GL_NONE;
    }

    return table[image ? 1 : 0][kind][shape];
}

// The cube type GL declared, for an image SPIRV-Cross declared as a 2D array
// of faces so its atomics would compile.
static GLenum cubeTypeFor2DArray(GLenum type, bool arrayed)
{
    switch (type)
    {
        case GL_SAMPLER_2D_ARRAY:              return arrayed ? GL_SAMPLER_CUBE_MAP_ARRAY : GL_SAMPLER_CUBE;
        case GL_INT_SAMPLER_2D_ARRAY:          return arrayed ? GL_INT_SAMPLER_CUBE_MAP_ARRAY : GL_INT_SAMPLER_CUBE;
        case GL_UNSIGNED_INT_SAMPLER_2D_ARRAY: return arrayed ? GL_UNSIGNED_INT_SAMPLER_CUBE_MAP_ARRAY : GL_UNSIGNED_INT_SAMPLER_CUBE;
        case GL_IMAGE_2D_ARRAY:                return arrayed ? GL_IMAGE_CUBE_MAP_ARRAY : GL_IMAGE_CUBE;
        case GL_INT_IMAGE_2D_ARRAY:            return arrayed ? GL_INT_IMAGE_CUBE_MAP_ARRAY : GL_INT_IMAGE_CUBE;
        case GL_UNSIGNED_INT_IMAGE_2D_ARRAY:   return arrayed ? GL_UNSIGNED_INT_IMAGE_CUBE_MAP_ARRAY : GL_UNSIGNED_INT_IMAGE_CUBE;
        default:                               return type;
    }
}

// Turn a SPIR-V type into the GL enum glGetActiveUniform is supposed to report.
// Without this every uniform reads back as GL_NONE, and MGL cannot see the
// size mismatch the spec requires it to reject.
static GLenum glTypeFromSpirv(spvc_compiler compiler, spvc_type_id type_id, GLint *array_size_out)
{
    spvc_type type = spvc_compiler_get_type_handle(compiler, type_id);

    if (array_size_out)
        *array_size_out = 1;

    if (!type)
        return GL_NONE;

    if (array_size_out && spvc_type_get_num_array_dimensions(type) > 0)
    {
        unsigned dim = spvc_type_get_array_dimension(type, 0);

        // a zero dimension is an unsized array, which GL reports as one element
        *array_size_out = dim ? (GLint)dim : 1;
    }

    unsigned vec = spvc_type_get_vector_size(type);
    unsigned cols = spvc_type_get_columns(type);

    switch (spvc_type_get_basetype(type))
    {
        case SPVC_BASETYPE_FP32:
            if (cols > 1)
            {
                // GL names matrices columns x rows, square ones by one number
                if (cols == 2) return vec == 2 ? GL_FLOAT_MAT2 : (vec == 3 ? GL_FLOAT_MAT2x3 : GL_FLOAT_MAT2x4);
                if (cols == 3) return vec == 3 ? GL_FLOAT_MAT3 : (vec == 2 ? GL_FLOAT_MAT3x2 : GL_FLOAT_MAT3x4);
                if (cols == 4) return vec == 4 ? GL_FLOAT_MAT4 : (vec == 2 ? GL_FLOAT_MAT4x2 : GL_FLOAT_MAT4x3);
                return GL_NONE;
            }
            if (vec == 1) return GL_FLOAT;
            if (vec == 2) return GL_FLOAT_VEC2;
            if (vec == 3) return GL_FLOAT_VEC3;
            if (vec == 4) return GL_FLOAT_VEC4;
            return GL_NONE;

        case SPVC_BASETYPE_FP64:
            if (cols > 1)
            {
                if (cols == 2) return vec == 2 ? GL_DOUBLE_MAT2 : (vec == 3 ? GL_DOUBLE_MAT2x3 : GL_DOUBLE_MAT2x4);
                if (cols == 3) return vec == 3 ? GL_DOUBLE_MAT3 : (vec == 2 ? GL_DOUBLE_MAT3x2 : GL_DOUBLE_MAT3x4);
                if (cols == 4) return vec == 4 ? GL_DOUBLE_MAT4 : (vec == 2 ? GL_DOUBLE_MAT4x2 : GL_DOUBLE_MAT4x3);
                return GL_NONE;
            }
            if (vec == 1) return GL_DOUBLE;
            if (vec == 2) return GL_DOUBLE_VEC2;
            if (vec == 3) return GL_DOUBLE_VEC3;
            if (vec == 4) return GL_DOUBLE_VEC4;
            return GL_NONE;

        case SPVC_BASETYPE_INT32:
            if (vec == 1) return GL_INT;
            if (vec == 2) return GL_INT_VEC2;
            if (vec == 3) return GL_INT_VEC3;
            if (vec == 4) return GL_INT_VEC4;
            return GL_NONE;

        case SPVC_BASETYPE_UINT32:
            if (vec == 1) return GL_UNSIGNED_INT;
            if (vec == 2) return GL_UNSIGNED_INT_VEC2;
            if (vec == 3) return GL_UNSIGNED_INT_VEC3;
            if (vec == 4) return GL_UNSIGNED_INT_VEC4;
            return GL_NONE;

        case SPVC_BASETYPE_BOOLEAN:
            if (vec == 1) return GL_BOOL;
            if (vec == 2) return GL_BOOL_VEC2;
            if (vec == 3) return GL_BOOL_VEC3;
            if (vec == 4) return GL_BOOL_VEC4;
            return GL_NONE;

        case SPVC_BASETYPE_SAMPLED_IMAGE:
        case SPVC_BASETYPE_IMAGE:
            return glSamplerTypeFromSpirv(compiler, type);

        default:
            return GL_NONE;
    }
}


// glslang lowers a bool in a uniform block to uint, because SPIR-V gives bools
// no memory layout. The GLSL source is the only place the real type survives,
// so look the member up there before reporting a type.
static bool scanDeclSaysBool(const char *src, const char *keyword, const char *block,
                             const char *member, int *vecsize)
{
    const char *p = src;
    size_t blen = block ? strlen(block) : 0;
    size_t klen = strlen(keyword);

    *vecsize = 1;

    if (!src || !member || !member[0])
        return false;

    while ((p = strstr(p, keyword)) != NULL)
    {
        const char *open, *close, *q;

        p += klen;

        // the block name, if we were given one, has to be the next word
        if (blen)
        {
            const char *w = p;

            while (*w == ' ' || *w == '\t' || *w == '\n' || *w == '\r') w++;

            if (strncmp(w, block, blen) != 0)
                continue;

            w += blen;
            while (*w == ' ' || *w == '\t' || *w == '\n' || *w == '\r') w++;

            // "uniform S s;" names the type, not a body
            if (*w != '{')
                continue;
        }

        open = strchr(p, '{');
        if (!open)
            break;

        close = strchr(open, '}');
        if (!close)
            break;

        for (q = open; q < close; q++)
        {
            int n = 0;

            if (!strncmp(q, "bool", 4) && (q == open + 1 || !isalnum((unsigned char)q[-1])))
                n = 1;
            else if (!strncmp(q, "bvec", 4) && q[4] >= '2' && q[4] <= '4')
                n = q[4] - '0';
            else
                continue;

            {
                const char *r = q + (n == 1 ? 4 : 5);
                size_t mlen = strlen(member);

                // every identifier up to the semicolon shares this type
                while (r < close && *r != ';')
                {
                    while (r < close && !isalnum((unsigned char)*r) && *r != '_') r++;

                    if (r < close && !strncmp(r, member, mlen) &&
                        !isalnum((unsigned char)r[mlen]) && r[mlen] != '_')
                    {
                        *vecsize = n;
                        return true;
                    }

                    while (r < close && (isalnum((unsigned char)*r) || *r == '_')) r++;

                    if (r < close && *r != ',' && *r != ';')
                        break;

                    if (r < close && *r == ',') r++;
                }
            }

            q += 4;
        }

        p = close;
    }

    return false;
}

// A bool member may be declared in the block itself or in a struct the block
// uses, so look in both before giving up and calling it a uint.
// glslang hands every default block uniform a location decoration of its own,
// numbered per stage, so the vertex and fragment stages both start at zero.
// Only a layout(location=) the source actually wrote is binding on GL, so look
// for that and let the linker number the rest.
static GLint explicitLayout(const char *src, const char *name, const char *key, const char *storage);

static GLint explicitUniformLocation(const char *src, const char *name)
{
    return explicitLayout(src, name, "location", "uniform");
}

static GLint explicitUniformLayout(const char *src, const char *name, const char *key)
{
    return explicitLayout(src, name, key, "uniform");
}

// A declaration's layout(key = N), in any of the number forms GLSL allows, or
// -1. storage is the word the declaration has to carry: uniform, in or out.
// -2 when the value is an expression rather than a number.
static GLint explicitLayout(const char *src, const char *name, const char *key, const char *storage)
{
    size_t slen = strlen(storage);
    size_t nlen = name ? strlen(name) : 0;
    size_t klen = strlen(key);
    const char *p = src;

    if (!src || !nlen)
        return -1;

    while ((p = strstr(p, name)) != NULL)
    {
        const char *stmt = p;
        const char *q;
        bool has_layout = false, has_uniform = false, has_location = false;
        const char *loc = NULL;

        if ((p != src && (isalnum((unsigned char)p[-1]) || p[-1] == '_')) ||
            isalnum((unsigned char)p[nlen]) || p[nlen] == '_')
        {
            p += nlen;
            continue;
        }

        while (stmt > src && stmt[-1] != ';' && stmt[-1] != '}' && stmt[-1] != '{')
            stmt--;

        for (q = stmt; q < p; q++)
        {
            if (!strncmp(q, "layout", 6))   has_layout = true;
            if (!strncmp(q, storage, slen) && (q == stmt || !isalnum((unsigned char)q[-1])) &&
                !isalnum((unsigned char)q[slen]) && q[slen] != '_')
                has_uniform = true;
            // the key itself, not the end of a name like vertex_index_location
            if (!strncmp(q, key, klen) && !isalnum((unsigned char)q[klen]) && q[klen] != '_' &&
                (q == stmt || (!isalnum((unsigned char)q[-1]) && q[-1] != '_')))
            {
                has_location = true;
                loc = q;
            }
        }

        if (has_layout && has_uniform && has_location && loc)
        {
            q = loc + klen;

            while (q < p && *q != '=') q++;

            if (q < p)
            {
                q++;
                while (q < p && (*q == ' ' || *q == '\t')) q++;
                if (q < p && isdigit((unsigned char)*q))
                    return (GLint)strtol(q, NULL, 0);

                // a constant expression the compiler has already worked out
                return -2;
            }
        }

        p += nlen;
    }

    return -1;
}

static bool sourceSaysBool(const char *src, const char *owner, const char *member, int *vecsize)
{
    if (scanDeclSaysBool(src, "uniform", owner, member, vecsize))
        return true;

    return scanDeclSaysBool(src, "struct", owner, member, vecsize);
}

static GLenum boolTypeForVecSize(int n)
{
    switch (n)
    {
        case 2: return GL_BOOL_VEC2;
        case 3: return GL_BOOL_VEC3;
        case 4: return GL_BOOL_VEC4;
    }

    return GL_BOOL;
}

// GL 4.6 section 7.3.1: a struct inside a uniform block is not a uniform of
// its own; its leaves are, named "Block.s.leaf". Walk down to them.
// How many leaves a struct flattens into, so the list can be sized for them.
static GLuint countBlockLeaves(spvc_compiler compiler, spvc_type st, unsigned depth)
{
    unsigned members = spvc_type_get_num_member_types(st);
    GLuint n = 0;

    if (depth > 8)
        return 0;

    for (unsigned m = 0; m < members; m++)
    {
        spvc_type mt = spvc_compiler_get_type_handle(compiler, spvc_type_get_member_type(st, m));

        if (!mt)
            continue;

        if (spvc_type_get_basetype(mt) == SPVC_BASETYPE_STRUCT)
        {
            spvc_type et = (spvc_type_get_num_array_dimensions(mt) > 0)
                         ? spvc_compiler_get_type_handle(compiler, spvc_type_get_base_type_id(mt))
                         : mt;
            GLuint elems = 1;

            for (unsigned d = 0; d < spvc_type_get_num_array_dimensions(mt); d++)
            {
                unsigned dim = spvc_type_get_array_dimension(mt, d);

                elems *= dim ? dim : 1;
            }

            if (et)
                n += elems * countBlockLeaves(compiler, et, depth + 1);
        }
        else
        {
            // an array of arrays is one entry per outer element
            GLuint outer = 1;

            for (unsigned d = 1; d < spvc_type_get_num_array_dimensions(mt); d++)
            {
                unsigned dim = spvc_type_get_array_dimension(mt, d);

                outer *= dim ? dim : 1;
            }

            n += outer;
        }
    }

    return n;
}

// The array levels of a block member, outermost first, and each level's stride.
// SPIR-V gives only the outermost stride; the inner levels are packed inside it.
static void blockArrayLevels(spvc_compiler compiler, spvc_type st, unsigned m, spvc_type mt,
                             GLint dims[4], GLint strides[4], GLint *nd)
{
    unsigned n = spvc_type_get_num_array_dimensions(mt), as = 0;

    *nd = n > 4 ? 4 : (GLint)n;

    if (*nd == 0)
        return;

    // SPIRV-Cross keeps the innermost size first
    for (GLint d = 0; d < *nd; d++)
    {
        unsigned v = spvc_type_get_array_dimension(mt, (unsigned)(*nd - 1 - d));

        dims[d] = v ? (GLint)v : 1;
    }

    strides[0] = spvc_compiler_type_struct_member_array_stride(compiler, st, m, &as) == SPVC_SUCCESS ? (GLint)as : 0;

    for (GLint d = 1; d < *nd; d++)
        strides[d] = strides[d - 1] / dims[d];
}

static void flattenBlockMembers(spvc_compiler compiler, Program *ptr, int stage,
                                spvc_type st, spvc_type_id st_id,
                                const char *prefix, unsigned depth,
                                GLint block_index, GLint base_offset,
                                GLuint *out, GLuint total)
{
    unsigned members = spvc_type_get_num_member_types(st);

    if (depth > 8)
        return;

    for (unsigned m = 0; m < members && *out < total; m++)
    {
        spvc_type_id mtid = spvc_type_get_member_type(st, m);
        spvc_type mt = spvc_compiler_get_type_handle(compiler, mtid);
        const char *mname = spvc_compiler_get_member_name(compiler, st_id, m);
        char name[512];
        unsigned off = 0, astride = 0, mstride = 0;
        GLint asize = 1;
        GLenum gl_type;

        if (!mt)
            continue;

        if (prefix && prefix[0])
            snprintf(name, sizeof name, "%s.%s", prefix, mname ? mname : "");
        else
            snprintf(name, sizeof name, "%s", mname ? mname : "");

        if (spvc_type_get_basetype(mt) == SPVC_BASETYPE_STRUCT)
        {
            // The array type carries no member names; its element type does.
            spvc_type_id etid = (spvc_type_get_num_array_dimensions(mt) > 0)
                              ? spvc_type_get_base_type_id(mt) : mtid;
            spvc_type et = spvc_compiler_get_type_handle(compiler, etid);
            unsigned sub = 0;
            GLint here = (spvc_compiler_type_struct_member_offset(compiler, st, m, &sub) == SPVC_SUCCESS)
                       ? base_offset + (GLint)sub : base_offset;
            GLint dims[4], strides[4], nd = 0, elems = 1;

            if (!et)
                continue;

            blockArrayLevels(compiler, st, m, mt, dims, strides, &nd);

            for (GLint d = 0; d < nd; d++)
                elems *= dims[d];

            // GL enumerates every element of an array of structures, every level of it
            for (GLint e = 0; e < elems && *out < total; e++)
            {
                char child[512];
                GLint at = here, rest = e;
                size_t l = (size_t)snprintf(child, sizeof child, "%s", name);

                // an array of one is still an array: GL names it "l[0].mA"
                for (GLint d = nd - 1; d >= 0; d--)
                {
                    GLint i = rest % dims[d];

                    rest /= dims[d];
                    at += i * strides[d];
                }

                rest = e;
                for (GLint d = 0; d < nd; d++)
                {
                    GLint below = 1;

                    for (GLint k = d + 1; k < nd; k++)
                        below *= dims[k];

                    l += (size_t)snprintf(child + l, sizeof child - l, "[%d]", (rest / below) % dims[d]);
                }

                flattenBlockMembers(compiler, ptr, stage, et, etid, child, depth + 1,
                                    block_index, at, out, total);
            }

            continue;
        }

        gl_type = glTypeFromSpirv(compiler, mtid, &asize);

        if (gl_type == 0)
            continue;

        // a uint that the source declared bool is a bool to GL
        if (gl_type == GL_UNSIGNED_INT || gl_type == GL_UNSIGNED_INT_VEC2 ||
            gl_type == GL_UNSIGNED_INT_VEC3 || gl_type == GL_UNSIGNED_INT_VEC4)
        {
            Shader *sh = ptr->shader_slots[stage];
            int n = 1;

            // scope the search to the declaration this member belongs to:
            // the same short name turns up in several structs
            const char *owner = spvc_compiler_get_name(compiler, (SpvId)st_id);

            if (sh && sh->src && mname && sourceSaysBool(sh->src, owner, mname, &n))
                gl_type = boolTypeForVecSize(n);
        }

        GLint dims[4], strides[4], nd = 0, outer = 1;

        blockArrayLevels(compiler, st, m, mt, dims, strides, &nd);

        for (GLint d = 0; d + 1 < nd; d++)
            outer *= dims[d];

        // an array of arrays is one GL uniform per outer element, "g[1][0]";
        // GL names an array "g[0]" even when it holds one element
        for (GLint o = 0; o < outer && *out < total; o++)
        {
            char full[512];
            size_t l = (size_t)snprintf(full, sizeof full, "%s", name);
            GLint shift = 0, rest = o;
            bool seen = false;

            for (GLint d = nd - 2; d >= 0; d--)
            {
                shift += (rest % dims[d]) * strides[d];
                rest /= dims[d];
            }

            rest = o;
            for (GLint d = 0; d + 1 < nd; d++)
            {
                GLint below = 1;

                for (GLint k = d + 1; k + 1 < nd; k++)
                    below *= dims[k];

                l += (size_t)snprintf(full + l, sizeof full - l, "[%d]", (rest / below) % dims[d]);
            }

            if (nd > 0)
                snprintf(full + l, sizeof full - l, "[0]");

            // a block declared in two stages is still one set of uniforms
            for (int prev = _VERTEX_SHADER; prev <= stage && !seen; prev++)
            {
                SpirvResourceList *pl = &ptr->block_uniforms[prev];
                GLuint limit = (prev == stage) ? *out : pl->count;

                for (GLuint k = 0; k < limit; k++)
                    if (pl->list[k].name && !strcmp(pl->list[k].name, full))
                        seen = true;
            }

            if (seen)
                continue;

            SpirvResource *dst = &ptr->block_uniforms[stage].list[*out];

            dst->type_id = mtid;
            dst->gl_type = gl_type;
            dst->array_size = nd > 1 ? dims[nd - 1] : asize;
            dst->name = strdup(full);
            dst->block_index = block_index;
            dst->offset = (spvc_compiler_type_struct_member_offset(compiler, st, m, &off) == SPVC_SUCCESS)
                        ? base_offset + (GLint)off + shift : -1;
            dst->array_stride = nd > 1 ? strides[nd - 1] :
                        (spvc_compiler_type_struct_member_array_stride(compiler, st, m, &astride) == SPVC_SUCCESS)
                        ? (GLint)astride : 0;
            dst->matrix_stride = (spvc_compiler_type_struct_member_matrix_stride(compiler, st, m, &mstride) == SPVC_SUCCESS)
                        ? (GLint)mstride : 0;
            dst->is_row_major = spvc_compiler_has_member_decoration(compiler, st_id, m, SpvDecorationRowMajor)
                        ? GL_TRUE : GL_FALSE;

            (*out)++;
        }
    }
}




/* ---- plain struct uniforms ---------------------------------------------
 *
 * "uniform S s;" is one SPIR-V variable and one Metal buffer, but GL calls
 * every leaf inside it an active uniform of its own, with its own location.
 * SPIRV-Cross emits the struct with Metal's ordinary C layout and no Offset
 * decorations, so the offsets have to be worked out the same way Metal does.
 */
static void mslTypeLayout(spvc_compiler compiler, spvc_type_id tid,
                          unsigned *out_size, unsigned *out_align, unsigned depth);

static unsigned mslScalarSize(spvc_basetype bt)
{
    switch (bt)
    {
        // SPIRV-Cross makes a bool in a buffer struct a short
        case SPVC_BASETYPE_BOOLEAN: return 2;
        case SPVC_BASETYPE_INT8:
        case SPVC_BASETYPE_UINT8:   return 1;
        case SPVC_BASETYPE_INT16:
        case SPVC_BASETYPE_UINT16:
        case SPVC_BASETYPE_FP16:    return 2;
        case SPVC_BASETYPE_INT64:
        case SPVC_BASETYPE_UINT64:
        case SPVC_BASETYPE_FP64:    return 8;
        default:                    return 4;
    }
}

static void mslTypeLayout(spvc_compiler compiler, spvc_type_id tid,
                          unsigned *out_size, unsigned *out_align, unsigned depth)
{
    spvc_type t = spvc_compiler_get_type_handle(compiler, tid);
    unsigned size = 4, align = 4;

    *out_size = 0;
    *out_align = 1;

    if (!t || depth > 8)
        return;

    if (spvc_type_get_basetype(t) == SPVC_BASETYPE_STRUCT)
    {
        unsigned members = spvc_type_get_num_member_types(t);
        unsigned offset = 0;

        align = 1;

        for (unsigned m = 0; m < members; m++)
        {
            unsigned ms = 0, ma = 1;

            mslTypeLayout(compiler, spvc_type_get_member_type(t, m), &ms, &ma, depth + 1);

            if (ma > align) align = ma;

            offset = (offset + ma - 1) & ~(ma - 1);
            offset += ms;
        }

        size = (offset + align - 1) & ~(align - 1);
    }
    else
    {
        unsigned scalar = mslScalarSize(spvc_type_get_basetype(t));
        unsigned vec = spvc_type_get_vector_size(t);
        unsigned cols = spvc_type_get_columns(t);
        unsigned col_size, col_align;

        if (vec == 0) vec = 1;
        if (cols == 0) cols = 1;

        // Metal pads a three component vector out to four
        col_size = scalar * (vec == 3 ? 4 : vec);
        col_align = col_size;

        size = col_size * cols;
        align = col_align;
    }

    // an array multiplies the element, which is already a multiple of its own
    // alignment
    {
        unsigned dims = spvc_type_get_num_array_dimensions(t);

        for (unsigned d = 0; d < dims; d++)
        {
            unsigned n = spvc_type_get_array_dimension(t, d);

            size *= (n ? n : 1);
        }
    }

    *out_size = size;
    *out_align = align;
}

static GLuint countStructLeaves(spvc_compiler compiler, spvc_type st, unsigned depth)
{
    unsigned members = spvc_type_get_num_member_types(st);
    GLuint n = 0;

    if (depth > 8)
        return 0;

    for (unsigned m = 0; m < members; m++)
    {
        spvc_type mt = spvc_compiler_get_type_handle(compiler, spvc_type_get_member_type(st, m));

        if (!mt)
            continue;

        if (spvc_type_get_basetype(mt) == SPVC_BASETYPE_STRUCT)
        {
            spvc_type et = (spvc_type_get_num_array_dimensions(mt) > 0)
                         ? spvc_compiler_get_type_handle(compiler, spvc_type_get_base_type_id(mt))
                         : mt;
            GLuint elems = 1;

            if (spvc_type_get_num_array_dimensions(mt) > 0)
            {
                unsigned dim = spvc_type_get_array_dimension(mt, 0);

                elems = dim ? dim : 1;
            }

            if (et)
                n += elems * countStructLeaves(compiler, et, depth + 1);
        }
        else
            n++;
    }

    return n;
}

typedef struct {
    char     name[256];
    GLenum   gl_type;
    GLint    array_size;
    GLint    array_stride;
    GLint    offset;
} MGLStructLeaf;

static void flattenStructLeaves(spvc_compiler compiler, Program *ptr, int stage,
                                spvc_type st, spvc_type_id st_id, const char *prefix,
                                unsigned depth, GLint base_offset,
                                MGLStructLeaf *out, GLuint *count, GLuint max)
{
    unsigned members = spvc_type_get_num_member_types(st);
    unsigned offset = 0;

    if (depth > 8)
        return;

    for (unsigned m = 0; m < members && *count < max; m++)
    {
        spvc_type_id mtid = spvc_type_get_member_type(st, m);
        spvc_type mt = spvc_compiler_get_type_handle(compiler, mtid);
        const char *mname = spvc_compiler_get_member_name(compiler, st_id, m);
        unsigned ms = 0, ma = 1;
        char name[256];

        if (!mt)
            continue;

        mslTypeLayout(compiler, mtid, &ms, &ma, 0);
        offset = (offset + ma - 1) & ~(ma - 1);

        if (prefix && prefix[0])
            snprintf(name, sizeof name, "%s.%s", prefix, mname ? mname : "");
        else
            snprintf(name, sizeof name, "%s", mname ? mname : "");

        if (spvc_type_get_basetype(mt) == SPVC_BASETYPE_STRUCT)
        {
            bool is_array = spvc_type_get_num_array_dimensions(mt) > 0;
            spvc_type_id etid = is_array ? spvc_type_get_base_type_id(mt) : mtid;
            spvc_type et = spvc_compiler_get_type_handle(compiler, etid);
            GLint elems = 1;
            unsigned es = 0, ea = 1;

            if (et)
            {
                mslTypeLayout(compiler, etid, &es, &ea, 0);

                if (is_array)
                {
                    unsigned dim = spvc_type_get_array_dimension(mt, 0);

                    elems = dim ? (GLint)dim : 1;
                }

                for (GLint e = 0; e < elems && *count < max; e++)
                {
                    char child[256];

                    if (is_array)
                        snprintf(child, sizeof child, "%s[%d]", name, e);
                    else
                        snprintf(child, sizeof child, "%s", name);

                    flattenStructLeaves(compiler, ptr, stage, et, etid, child, depth + 1,
                                        base_offset + (GLint)offset + e * (GLint)es,
                                        out, count, max);
                }
            }

            offset += ms;
            continue;
        }

        {
            GLint asize = 1;
            GLenum gl_type = glTypeFromSpirv(compiler, mtid, &asize);
            unsigned stride = ms;

            if (gl_type == 0)
            {
                offset += ms;
                continue;
            }

            if (asize > 1 || spvc_type_get_num_array_dimensions(mt) > 0)
            {
                stride = (asize > 0) ? ms / (unsigned)asize : ms;

                if (strlen(name) + 4 < sizeof name)
                    strcat(name, "[0]");
            }

            // a uint the source declared bool is a bool to GL
            if (gl_type == GL_UNSIGNED_INT || gl_type == GL_UNSIGNED_INT_VEC2 ||
                gl_type == GL_UNSIGNED_INT_VEC3 || gl_type == GL_UNSIGNED_INT_VEC4)
            {
                Shader *sh = ptr->shader_slots[stage];
                int n = 1;
                const char *owner = spvc_compiler_get_name(compiler, (SpvId)st_id);

                if (sh && sh->src && mname && sourceSaysBool(sh->src, owner, mname, &n))
                    gl_type = boolTypeForVecSize(n);
            }

            snprintf(out[*count].name, sizeof out[*count].name, "%s", name);
            out[*count].gl_type = gl_type;
            out[*count].array_size = asize > 0 ? asize : 1;
            out[*count].array_stride = (GLint)stride;
            out[*count].offset = base_offset + (GLint)offset;
            (*count)++;
        }

        offset += ms;
    }
}

// Append the leaves of every plain struct uniform to the stage's resource list.
// Each keeps the owner's location in binding so a write knows which buffer it
// belongs to, and msl_index stays MGL_NO_LOCATION so the renderer does not try
// to bind a buffer for it.
static void addStructUniformLeaves(spvc_compiler compiler, Program *ptr, int stage)
{
    SpirvResourceList *list = &ptr->spirv_resources_list[stage][SPVC_RESOURCE_TYPE_UNIFORM_CONSTANT];
    GLuint original = list->count;

    for (GLuint i = 0; i < original; i++)
    {
        spvc_type t = spvc_compiler_get_type_handle(compiler, list->list[i].type_id);
        spvc_type_id st_id;
        spvc_type st;
        MGLStructLeaf *leaves;
        GLuint n = 0, total;
        unsigned ssize = 0, salign = 1;
        SpirvResource *grown;

        if (!t || spvc_type_get_basetype(t) != SPVC_BASETYPE_STRUCT)
            continue;

        st_id = list->list[i].base_type_id;
        st = spvc_compiler_get_type_handle(compiler, st_id);

        if (!st)
            continue;

        // "uniform S s[3]" is s[0].a, s[1].a and so on, one struct after another
        GLint elems = 1;
        unsigned es = 0, ea = 1;

        if (spvc_type_get_num_array_dimensions(t) > 0)
        {
            unsigned dim = spvc_type_get_array_dimension(t, 0);

            elems = dim ? (GLint)dim : 1;
            mslTypeLayout(compiler, st_id, &es, &ea, 0);
        }

        total = countStructLeaves(compiler, st, 0) * (GLuint)elems;

        if (total == 0 || total > 512)
            continue;

        leaves = (MGLStructLeaf *)calloc(total, sizeof(MGLStructLeaf));

        if (!leaves)
            continue;

        for (GLint e = 0; e < elems; e++)
        {
            char name[256];

            if (spvc_type_get_num_array_dimensions(t) > 0)
                snprintf(name, sizeof name, "%s[%d]", list->list[i].name, e);
            else
                snprintf(name, sizeof name, "%s", list->list[i].name);

            flattenStructLeaves(compiler, ptr, stage, st, st_id, name,
                                0, e * (GLint)es, leaves, &n, total);
        }

        mslTypeLayout(compiler, list->list[i].type_id, &ssize, &salign, 0);

        grown = (SpirvResource *)realloc(list->list, (list->count + n) * sizeof(SpirvResource));

        if (!grown)
        {
            free(leaves);
            continue;
        }

        list->list = grown;

        for (GLuint k = 0; k < n; k++)
        {
            SpirvResource *dst = &list->list[list->count];

            memset(dst, 0, sizeof *dst);
            dst->name = strdup(leaves[k].name);
            dst->gl_type = leaves[k].gl_type;
            dst->array_size = leaves[k].array_size;
            dst->array_stride = leaves[k].array_stride;
            dst->offset = leaves[k].offset;
            dst->block_index = -1;
            dst->block_size = (GLint)ssize;
            dst->binding = list->list[i].location;   // filled in once locations are numbered
            dst->location = MGL_NO_LOCATION;
            dst->msl_index = MGL_NO_LOCATION;
            dst->_id = list->list[i]._id;
            list->count++;
        }

        free(leaves);
    }
}

// The control stage writes a buffer the evaluation stage reads back, and
// SPIRV-Cross lays each side out from that stage's own declarations. An
// output the evaluation shader never declares would shift everything after
// it, so it is told about every one, and pads its side to match. Built-ins
// are handled by mglTouchTessInputs instead.

static void addTessInterfaceVar(spvc_compiler c, bool input, unsigned location, unsigned component,
                                unsigned vecsize, SpvBuiltIn builtin, bool patch)
{
    spvc_msl_shader_interface_var_2 v;

    spvc_msl_shader_interface_var_init_2(&v);
    v.location = location;
    // two variables can share a location through component=, and SPIRV-Cross
    // keys these by both, so a missing component made the second overwrite the first
    v.component = component;
    v.vecsize = vecsize;
    v.builtin = builtin;
    v.rate = patch ? SPVC_MSL_SHADER_VARIABLE_RATE_PER_PATCH : SPVC_MSL_SHADER_VARIABLE_RATE_PER_VERTEX;

    if (input)
        spvc_compiler_msl_add_shader_input_2(c, &v);
    else
        spvc_compiler_msl_add_shader_output_2(c, &v);
}

static void declareTessInterface(spvc_compiler compiler_msl, Program *pptr, int stage)
{
    bool input = stage == _TESS_EVALUATION_SHADER;
    Spirv *tcs = &pptr->spirv[_TESS_CONTROL_SHADER];

    if (!input || !pptr->tess.has_control || tcs->ir == NULL)
        return;

    // the control stage pins its own built-ins; the evaluation stage learns
    // about everything from the control stage's SPIR-V
    spvc_context ctx = NULL;
    spvc_parsed_ir ir = NULL;
    spvc_compiler c = NULL;
    spvc_resources res = NULL;
    const spvc_reflected_resource *list = NULL;
    size_t count = 0;

    if (spvc_context_create(&ctx) != SPVC_SUCCESS ||
        spvc_context_parse_spirv(ctx, tcs->ir, tcs->size, &ir) != SPVC_SUCCESS ||
        spvc_context_create_compiler(ctx, SPVC_BACKEND_NONE, ir, SPVC_CAPTURE_MODE_TAKE_OWNERSHIP, &c) != SPVC_SUCCESS ||
        spvc_compiler_create_shader_resources(c, &res) != SPVC_SUCCESS ||
        spvc_resources_get_resource_list_for_type(res, SPVC_RESOURCE_TYPE_STAGE_OUTPUT, &list, &count) != SPVC_SUCCESS)
    {
        if (ctx)
            spvc_context_destroy(ctx);
        return;
    }

    for (size_t i = 0; i < count; i++)
    {
        spvc_type type = spvc_compiler_get_type_handle(c, list[i].base_type_id);
        bool patch = spvc_compiler_has_decoration(c, list[i].id, SpvDecorationPatch);
        bool block = spvc_type_get_basetype(type) == SPVC_BASETYPE_STRUCT;

        if (block)
        {
            unsigned members = spvc_type_get_num_member_types(type);
            unsigned base = spvc_compiler_has_decoration(c, list[i].id, SpvDecorationLocation)
                          ? spvc_compiler_get_decoration(c, list[i].id, SpvDecorationLocation) : 0;
            unsigned next = base;

            for (unsigned m = 0; m < members; m++)
            {
                spvc_type mt = spvc_compiler_get_type_handle(c, spvc_type_get_member_type(type, m));
                unsigned vec = spvc_type_get_vector_size(mt);
                unsigned cols = spvc_type_get_columns(mt);
                unsigned n = 1;

                for (unsigned d = 0; d < spvc_type_get_num_array_dimensions(mt); d++)
                    n *= spvc_type_get_array_dimension(mt, d) ? spvc_type_get_array_dimension(mt, d) : 1;

                if (spvc_compiler_has_member_decoration(c, list[i].base_type_id, m, SpvDecorationBuiltIn))
                    continue;

                if (spvc_compiler_has_member_decoration(c, list[i].base_type_id, m, SpvDecorationLocation))
                    next = spvc_compiler_get_member_decoration(c, list[i].base_type_id, m, SpvDecorationLocation);

                unsigned comp = spvc_compiler_has_member_decoration(c, list[i].base_type_id, m, SpvDecorationComponent)
                              ? spvc_compiler_get_member_decoration(c, list[i].base_type_id, m, SpvDecorationComponent) : 0;

                for (unsigned k = 0; k < cols * n; k++)
                    addTessInterfaceVar(compiler_msl, true, next++, comp, vec, SpvBuiltInMax, patch);
            }

            continue;
        }

        if (!spvc_compiler_has_decoration(c, list[i].id, SpvDecorationLocation))
            continue;

        unsigned loc = spvc_compiler_get_decoration(c, list[i].id, SpvDecorationLocation);
        unsigned vec = spvc_type_get_vector_size(type);
        unsigned cols = spvc_type_get_columns(type);
        unsigned dims = spvc_type_get_num_array_dimensions(type);
        unsigned n = 1;

        // a per-vertex output's outermost dimension is the vertex, not a location
        for (unsigned d = 0; d < dims; d++)
        {
            if (!patch && d == dims - 1)
                break;

            n *= spvc_type_get_array_dimension(type, d) ? spvc_type_get_array_dimension(type, d) : 1;
        }

        unsigned comp = spvc_compiler_has_decoration(c, list[i].id, SpvDecorationComponent)
                      ? spvc_compiler_get_decoration(c, list[i].id, SpvDecorationComponent) : 0;

        for (unsigned k = 0; k < cols * n; k++)
            addTessInterfaceVar(compiler_msl, true, loc + k, comp, vec, SpvBuiltInMax, patch);
    }

    spvc_context_destroy(ctx);
}

// `sp` is where the SPIR-V comes from and where the entry point name is left;
// it is ptr->spirv[stage] for a stage the application wrote, and somewhere else
// for one MGL generated. `entry_override` names a generated stage, which has no
// shader object to take a name from.
static char *spirvToMetal(GLMContext ctx, Program *ptr, int stage, Spirv *sp, const char *entry_override);

// --- the SPIRV-Cross step in the shader cache ---------------------------------------

// Adding a field to SpirvResource means adding it to putResource and getResource.
_Static_assert(sizeof(SpirvResource) == 152, "SpirvResource changed; update the shader cache");

#define RES_FIELDS(X) \
    X(_id) X(base_type_id) X(type_id) X(set) X(binding) X(location) X(explicit_location) \
    X(msl_index) X(msl_guess) X(msl_sampler_index) X(gl_type) X(array_size) X(dims) X(dim_count) \
    X(tex_unit) X(block_size) X(fixed_size) X(member_count) X(block_index) X(offset) X(array_stride) \
    X(matrix_stride) X(is_row_major) X(cube_as_array) X(atomic) X(atomic_buffer) X(precision) \
    X(flat) X(is_array) X(has_binding) X(read_only)

static void putList(MglBlob *b, const SpirvResourceList *l)
{
    GLuint count = l->list ? l->count : 0;

    mglBlobPutU32(b, count);

    for (GLuint i = 0; i < count; i++)
    {
        const SpirvResource *r = &l->list[i];
        GLuint eb = r->element_binding ? (GLuint)(r->array_size > 0 ? r->array_size : 1) : 0;
        GLuint eu = r->element_unit ? (GLuint)r->array_size : 0;

#define PUT(f) mglBlobPut(b, &r->f, sizeof r->f);
        RES_FIELDS(PUT)
#undef PUT
        mglBlobPutStr(b, r->name);
        mglBlobPutU32(b, eb);
        mglBlobPut(b, r->element_binding, eb * sizeof(GLuint));
        mglBlobPutU32(b, eu);
        mglBlobPut(b, r->element_unit, eu * sizeof(GLint));
    }
}

static bool getList(MglBlob *b, SpirvResourceList *l)
{
    GLuint count = mglBlobGetU32(b);

    freeResourceList(l);

    if (count > 65536)
        return false;

    l->list = (SpirvResource *)calloc(count ? count : 1, sizeof(SpirvResource));

    if (l->list == NULL)
        return false;

    for (GLuint i = 0; i < count && !b->bad; i++)
    {
        SpirvResource *r = &l->list[i];

#define GET(f) mglBlobGet(b, &r->f, sizeof r->f);
        RES_FIELDS(GET)
#undef GET
        r->name = mglBlobGetStr(b);
        l->count = i + 1;

        GLuint eb = mglBlobGetU32(b);

        if (eb && eb < 65536 && (r->element_binding = (GLuint *)calloc(eb, sizeof(GLuint))))
            mglBlobGet(b, r->element_binding, eb * sizeof(GLuint));
        else if (eb)
            b->bad = true;

        GLuint eu = mglBlobGetU32(b);

        if (eu && eu < 65536 && (r->element_unit = (GLint *)calloc(eu, sizeof(GLint))))
            mglBlobGet(b, r->element_unit, eu * sizeof(GLint));
        else if (eu)
            b->bad = true;
    }

    return !b->bad;
}

static void hashWords(MglHash *h, const Spirv *sp)
{
    mglHashBytes(h, sp->ir, sp->ir ? sp->size * sizeof(unsigned int) : 0);
}

// Everything the step reads: the SPIR-V, the program's shaders, bindings and
// state as it stands, and the context's limits.
static bool mslCacheKey(GLMContext ctx, Program *ptr, int stage, Spirv *sp, const char *entry_override,
                        char hex[65])
{
    MglHash h;
    MglBlob lists = { 0 };

    if (!mglShaderCacheOn() || ptr == NULL)
        return false;

    mglHashBegin(&h, "msl");
    mglHashU32(&h, (uint32_t)stage);
    mglHashStr(&h, entry_override);
    hashWords(&h, sp);

#ifdef MGL_OGL_ES
    mglHashU32(&h, ctx->es != NULL);
#endif
#ifdef MGL_COMPAT_CONTEXTS
    mglHashU32(&h, ctx->compat != NULL);
#endif
    {
        GLuint limits[] = {
            STATE_VAR(max_vertex_atomic_counters), STATE_VAR(max_vertex_atomic_counter_buffers),
            STATE_VAR(max_tess_control_atomic_counters), STATE_VAR(max_tess_control_atomic_counter_buffers),
            STATE_VAR(max_tess_evaluation_atomic_counters), STATE_VAR(max_tess_evaluation_atomic_counter_buffers),
            STATE_VAR(max_geometry_atomic_counters), STATE_VAR(max_geometry_atomic_counter_buffers),
            STATE_VAR(max_fragment_atomic_counters), STATE_VAR(max_fragment_atomic_counter_buffers),
            STATE_VAR(max_compute_atomic_counters), STATE_VAR(max_compute_atomic_counter_buffers),
        };

        mglHashBytes(&h, limits, sizeof limits);
    }

    mglHashU32(&h, ptr->building_vs_raster);
    mglHashU32(&h, ptr->building_vs_noraster);
    mglHashU32(&h, ptr->building_fs_sample_rate);
    mglHashU32(&h, (uint32_t)ptr->cull.count);
    mglHashBytes(&h, &ptr->tess, sizeof ptr->tess);
    // the macros MSL is fenced under (MGL_FN_MACRO_NAMES): MSL cached by a
    // build that fenced fewer is never read as fenced
    {
        static const char *const fenced[MGL_FN_MACRO_COUNT] = MGL_FN_MACRO_NAMES;

        mglHashStr(&h, "fences 5");
        for (int i = 0; i < MGL_FN_MACRO_COUNT; i++)
            mglHashStr(&h, fenced[i]);
    }

    mglHashU32(&h, ptr->geom_shader != NULL);
    if (ptr->geom_shader)
    {
        mglHashStr(&h, ptr->geom_shader->src);
        mglHashU32(&h, ptr->geom.in_primitive);
        mglHashU32(&h, ptr->geom.out_primitive);
        mglHashU32(&h, (uint32_t)ptr->geom.max_vertices);
        mglHashU32(&h, (uint32_t)ptr->geom.invocations);
        mglHashU32(&h, ptr->geom.writes_primitive_id);
    }

    for (int s = 0; s < _MAX_SHADER_TYPES; s++)
    {
        hashWords(&h, &ptr->spirv[s]);

        for (int k = 0; k < 1 + MGL_STAGE_EXTRA_UNITS; k++)
        {
            Shader *sh = k == 0 ? ptr->shader_slots[s] : ptr->also_attached[s][k - 1];

            mglHashU32(&h, sh != NULL);
            if (sh == NULL)
                continue;

            mglHashU32(&h, sh->type);
            mglHashStr(&h, sh->src);
            mglHashStr(&h, sh->pp_src);
            mglHashStr(&h, mglShaderPreprocessed(sh));
        }

        for (int t = 0; t < MAX_SPVC_RESOURCE_TYPES; t++)
            putList(&lists, &ptr->spirv_resources_list[s][t]);
        putList(&lists, &ptr->block_uniforms[s]);
        mglBlobPutU32(&lists, (uint32_t)ptr->bindless[s].count);
        mglBlobPut(&lists, ptr->bindless[s].slot, sizeof ptr->bindless[s].slot);
        mglBlobPut(&lists, ptr->bindless[s].is_sampler, sizeof ptr->bindless[s].is_sampler);
        mglBlobPutU32(&lists, ptr->tex_table[s]);
    }

    if (lists.bad)
    {
        mglBlobFree(&lists);
        return false;
    }

    mglHashBytes(&h, lists.data, lists.len);
    mglBlobFree(&lists);

    for (GLint b = 0; b < 32; b++)
    {
        mglHashStr(&h, b < ptr->attrib_bind_count ? ptr->attrib_binds[b].name : NULL);
        mglHashU32(&h, b < ptr->attrib_bind_count ? ptr->attrib_binds[b].location : 0);
        mglHashStr(&h, b < ptr->frag_bind_count ? ptr->frag_binds[b].name : NULL);
        mglHashU32(&h, b < ptr->frag_bind_count ? ptr->frag_binds[b].location : 0);
        mglHashU32(&h, b < ptr->frag_bind_count ? ptr->frag_binds[b].index : 0);
    }

    mglHashBytes(&h, ptr->attrib_alias, sizeof ptr->attrib_alias);
    mglHashBytes(&h, &ptr->local_workgroup_size, sizeof ptr->local_workgroup_size);

    mglHashEnd(&h, hex);
    return true;
}

// what the step leaves behind, besides the MSL
static void putMslResult(MglBlob *b, Program *ptr, int stage, Spirv *sp, const char *msl)
{
    mglBlobPutStr(b, msl);
    mglBlobPutStr(b, sp->entry_point);
    mglBlobPutU32(b, sp->plain_table);
    mglBlobPutU32(b, sp->needs_sizes);
    mglBlobPutU32(b, sp->raster_off);

    for (int t = 0; t < MAX_SPVC_RESOURCE_TYPES; t++)
        putList(b, &ptr->spirv_resources_list[stage][t]);
    putList(b, &ptr->block_uniforms[stage]);

    mglBlobPutU32(b, (uint32_t)ptr->bindless[stage].count);
    mglBlobPut(b, ptr->bindless[stage].slot, sizeof ptr->bindless[stage].slot);
    mglBlobPut(b, ptr->bindless[stage].is_sampler, sizeof ptr->bindless[stage].is_sampler);
    mglBlobPutU32(b, ptr->tex_table[stage]);
    mglBlobPut(b, ptr->attrib_alias, sizeof ptr->attrib_alias);
    mglBlobPutU32(b, ptr->local_workgroup_size.x);
    mglBlobPutU32(b, ptr->local_workgroup_size.y);
    mglBlobPutU32(b, ptr->local_workgroup_size.z);
    mglBlobPut(b, &ptr->tess, sizeof ptr->tess);
}

static char *getMslResult(MglBlob *b, Program *ptr, int stage, Spirv *sp, const char *entry_override)
{
    char *msl = mglBlobGetStr(b);
    char *entry = mglBlobGetStr(b);
    GLboolean plain = (GLboolean)mglBlobGetU32(b);
    GLboolean sizes = (GLboolean)mglBlobGetU32(b);
    GLboolean raster_off = (GLboolean)mglBlobGetU32(b);

    if (msl == NULL || entry == NULL || b->bad)
    {
        free(msl);
        free(entry);
        return NULL;
    }

    for (int t = 0; t < MAX_SPVC_RESOURCE_TYPES; t++)
        getList(b, &ptr->spirv_resources_list[stage][t]);
    getList(b, &ptr->block_uniforms[stage]);

    ptr->bindless[stage].count = (int)mglBlobGetU32(b);
    mglBlobGet(b, ptr->bindless[stage].slot, sizeof ptr->bindless[stage].slot);
    mglBlobGet(b, ptr->bindless[stage].is_sampler, sizeof ptr->bindless[stage].is_sampler);
    ptr->tex_table[stage] = mglBlobGetU32(b);
    mglBlobGet(b, ptr->attrib_alias, sizeof ptr->attrib_alias);
    ptr->local_workgroup_size.x = mglBlobGetU32(b);
    ptr->local_workgroup_size.y = mglBlobGetU32(b);
    ptr->local_workgroup_size.z = mglBlobGetU32(b);
    mglBlobGet(b, &ptr->tess, sizeof ptr->tess);

    if (b->bad)
    {
        free(msl);
        free(entry);
        return NULL;
    }

    sp->plain_table = plain;
    sp->needs_sizes = sizes;
    sp->raster_off = raster_off;
    free(sp->entry_point);
    sp->entry_point = entry;

    if (entry_override == NULL && ptr->shader_slots[stage])
    {
        free((void *)ptr->shader_slots[stage]->entry_point);
        ptr->shader_slots[stage]->entry_point = strdup(entry);
    }

    return msl;
}

// SPIRV-Cross fences its depth fix-up under SPV_CLIP_ZERO_TO_ONE, a name an
// application can give a uniform, function or local, which the MSL keeps: a
// variant compiled with the macro defined would turn it into "1". Its fence
// lines, which only SPIRV-Cross writes (a directive alone on its line), are
// renamed to gl_MGLClipZeroToOne, which no application can declare (see
// MGL_FN_MACRO_NAMES). Returns msl itself when it has none, else a copy the
// caller frees.
static char *renameClipFence(char *msl)
{
    static const char from[] = "#ifndef SPV_CLIP_ZERO_TO_ONE\n", to[] = "#ifndef gl_MGLClipZeroToOne\n";
    size_t n = 0;

    for (const char *at = strstr(msl, from); at; at = strstr(at + 1, from))
        n++;
    if (n == 0)
        return msl;

    char *out = malloc(strlen(msl) + n * (sizeof to) + 1), *w = out;
    const char *r = msl;

    if (out == NULL)
        return NULL;
    for (const char *at = strstr(r, from); at; at = strstr(r, from))
    {
        const char *line = at;

        // only at the start of a line, after its indent
        while (line > msl && (line[-1] == ' ' || line[-1] == '\t'))
            line--;
        memcpy(w, r, (size_t)(at - r));                 w += at - r;
        if (line == msl || line[-1] == '\n')
        {
            memcpy(w, to, sizeof to - 1);               w += sizeof to - 1;
        }
        else
        {
            memcpy(w, from, sizeof from - 1);           w += sizeof from - 1;
        }
        r = at + sizeof from - 1;
    }
    strcpy(w, r);
    return out;
}

// The page check SPIRV-Cross puts around every storage image access, fenced
// so that the function compiles without it unless gl_MGLPageChecks is 1. The
// check is what makes a load from an uncommitted page of a sparse texture, or
// from a unit with nothing valid bound, read zero and a store to one do
// nothing (ARB_sparse_texture2; GL 4.6 core 8.26); on any other unit it does
// nothing but costs, so the renderer compiles the checked form only for a
// draw whose image units need it (pageCheckStages:). A helper that does not
// read exactly as expected is left unfenced: always checked.
// Returns head followed by msl, fenced (and its clip fence renamed), in
// memory the caller frees.
static char *fencePageChecks(const char *head, const char *msl);

char *mglFenceMsl(const char *head, const char *msl)
{
    char *fenced = fencePageChecks(head, msl), *out;

    if (fenced == NULL)
        return NULL;
    out = renameClipFence(fenced);
    if (out != fenced)
        free(fenced);
    return out;
}

static char *fencePageChecks(const char *head, const char *msl)
{
    static const char sig[] = "static inline bool spvPageMissing(constant spvTexParam& p, int4 c) {";
    static const char open[] = "#ifndef gl_MGLPageChecks\n#define gl_MGLPageChecks 0\n#endif\n#if gl_MGLPageChecks\n";
    static const char close[] = "\n#else\nstatic inline bool spvPageMissing(constant spvTexParam&, int4) { return false; }\n#endif";
    const char *at = strstr(msl, sig);
    const char *end = at ? strchr(at, '\n') : NULL;
    size_t head_len = strlen(head), len = strlen(msl);
    char *out;

    // the helper is one line; a second copy would be a different shape
    if (at && (!end || strstr(at + 1, sig) || (at != msl && at[-1] != '\n')))
        at = NULL;

    out = malloc(head_len + len + (at ? sizeof open + sizeof close : 0) + 1);
    if (out == NULL)
        return NULL;

    memcpy(out, head, head_len);
    if (at == NULL)
    {
        memcpy(out + head_len, msl, len + 1);
        return out;
    }

    char *w = out + head_len;

    memcpy(w, msl, (size_t)(at - msl));                 w += at - msl;
    memcpy(w, open, sizeof open - 1);                   w += sizeof open - 1;
    memcpy(w, at, (size_t)(end - at));                  w += end - at;
    memcpy(w, close, sizeof close - 1);                 w += sizeof close - 1;
    strcpy(w, end);
    return out;
}

// The texture-parameter wrapper SPIRV-Cross puts around sampling (the GL
// border colour Metal's sampler cannot hold, the texture's LOD bias, a cube
// map's per-face clamp when seamless filtering is off), fenced so that the
// function compiles without it unless gl_MGLTexWrap is 1. Each helper that reads
// the parameters is kept as written under the fence and returns its first
// argument without it; each read of a bias becomes gl_MGLLodBias(..), 0.0
// without the fence. Compiled at 0, nothing reads spvTexParams for sampling,
// so the per-sample size, level-count and LOD queries the helpers take as
// arguments are dropped, and so is the parameter buffer itself unless storage
// images read it (a multisampled image's sample count, the page map). The
// renderer compiles the wrapped form only for a draw that needs it
// (texWrapScan). Anything that does not read exactly as expected leaves the
// MSL unfenced: always wrapped, correct, without the saving.
// Returns msl, fenced, in memory the caller frees.
static const struct { const char *name, *sig, *plain; } texWrapHelpers[] = {
    { " spvTexBorder(",
      "template<typename T> inline vec<T, 4> spvTexBorder(vec<T, 4> v, constant spvTexParam& p, float3 c) {",
      "template<typename T> inline vec<T, 4> spvTexBorder(vec<T, 4> v, constant spvTexParam&, float3) { return v; }" },
    { " spvTexBorderF(",
      "template<typename T> inline vec<T, 4> spvTexBorderF(vec<T, 4> v, constant spvTexParam& p, float3 c, "
      "float3 sz, float lod, float levels) {",
      "template<typename T> inline vec<T, 4> spvTexBorderF(vec<T, 4> v, constant spvTexParam&, float3, float3, "
      "float, float) { return v; }" },
    { " spvGatherBorder(",
      "template<typename T, typename Tex> inline vec<T, 4> spvGatherBorder(vec<T, 4> v, constant spvTexParam& p, "
      "Tex t, float2 c, int2 o0, int2 o1, int2 o2, int2 o3, uint comp, bool each) {",
      "template<typename T, typename Tex> inline vec<T, 4> spvGatherBorder(vec<T, 4> v, constant spvTexParam&, "
      "Tex, float2, int2, int2, int2, int2, uint, bool) { return v; }" },
    { " spvCubeClamp(",
      "template<typename T> inline float3 spvCubeClamp(float3 d, constant spvTexParam& p, T t, float lod) {",
      "template<typename T> inline float3 spvCubeClamp(float3 d, constant spvTexParam&, T, float) { return d; }" },
};

// The names SPIRV-Cross declares as parameter records, outside the helpers:
// the entry point's "constant spvTexParam* spvTexParams", a function's
// "constant spvTexParam& <name>TexP" (or "*" for an array), and the constant
// spvTexParamNone. Only an expression rooted at one of these is a record; an
// application's own member named lodBias, through whatever name, is not.
typedef struct { const char *name[64]; size_t len[64]; int count; } TexParamNames;

static bool texParamNamesAdd(TexParamNames *names, const char *line, size_t ll)
{
    static const char *const decl[] = { "constant spvTexParam* ", "constant spvTexParam& ", "constant spvTexParam " };

    for (int d = 0; d < 3; d++)
    {
        size_t dl = strlen(decl[d]);

        for (const char *at = line; (at = strstr(at, decl[d])) && at + dl <= line + ll; at += dl)
        {
            const char *n = at + dl, *e = n;

            while (e < line + ll && (isalnum((unsigned char)*e) || *e == '_'))
                e++;
            if (e == n)
                continue;

            bool known = false;

            for (int k = 0; k < names->count && !known; k++)
                known = names->len[k] == (size_t)(e - n) && !memcmp(names->name[k], n, (size_t)(e - n));
            if (known)
                continue;
            if (names->count == 64)
                return false;
            names->name[names->count] = n;
            names->len[names->count++] = (size_t)(e - n);
        }
    }
    return true;
}

// The start of the expression whose ".lodBias" begins at dot: an identifier
// followed by any number of [..] and (..), as SPIRV-Cross writes
// spvTexParams[n], (&spvTexParams[n])[i] and xTexP[i]. *record says whether it
// is rooted at a name of names, a parameter record. NULL when it is neither a
// record nor plainly the application's: an expression it cannot read, or one
// rooted at a name that looks like a record's (spvTexParams, ..TexP) but is
// not declared as one.
static const char *texParamExprStart(const TexParamNames *names, const char *text, const char *dot, bool *record)
{
    *record = false;

    const char *i = dot;

    while (i > text)
    {
        char c = i[-1];

        if (c == ']' || c == ')')
        {
            int depth = 0;

            do
            {
                i--;
                if (*i == ']' || *i == ')')
                    depth++;
                else if (*i == '[' || *i == '(')
                    depth--;
                if (*i == '\n')
                    return NULL;
            } while (depth > 0 && i > text);
            if (depth)
                return NULL;
        }
        else if (isalnum((unsigned char)c) || c == '_')
            i--;
        else
            break;
    }

    if (i == dot)
        return NULL;

    // the root: the first identifier, after any "(" and "&" of (&x[n])[i]
    const char *r = i, *e;

    while (r < dot && (*r == '(' || *r == '&'))
        r++;
    for (e = r; e < dot && (isalnum((unsigned char)*e) || *e == '_'); e++)
        ;
    if (e == r || isdigit((unsigned char)*r))
        return NULL;
    for (int k = 0; k < names->count; k++)
        if (names->len[k] == (size_t)(e - r) && !memcmp(names->name[k], r, (size_t)(e - r)))
        {
            *record = true;
            return i;
        }

    // the application's own member, unless its name could be mistaken for a
    // record's, which leaves the shader as SPIRV-Cross wrote it
    char root[256];
    size_t n = (size_t)(e - r);

    if (n >= sizeof root)
        return NULL;
    memcpy(root, r, n);
    root[n] = 0;
    return strstr(root, "spvTexParam") || strstr(root, "TexP") ? NULL : i;
}

// which of texWrapHelpers the line defines, or -1: the name before the
// line's first parenthesis, on a line that starts a template or an inline
static int texWrapHelperDefined(const char *line, size_t ll)
{
    if (strncmp(line, "template<", 9) && strncmp(line, "static inline", 13))
        return -1;

    const char *paren = memchr(line, '(', ll);

    if (paren == NULL)
        return -1;
    for (int h = 0; h < (int)(sizeof texWrapHelpers / sizeof texWrapHelpers[0]); h++)
    {
        size_t n = strlen(texWrapHelpers[h].name);

        if ((size_t)(paren + 1 - line) >= n && !memcmp(paren + 1 - n, texWrapHelpers[h].name, n))
            return h;
    }
    return -1;
}

char *mglFenceTexWrap(const char *msl)
{
    static const char pre[] = "#ifndef gl_MGLTexWrap\n#define gl_MGLTexWrap 0\n#endif\n#if gl_MGLTexWrap\n"
                              "#define gl_MGLLodBias(p) ((p).lodBias)\n#else\n#define gl_MGLLodBias(p) 0.0\n#endif\n";
    static const char bias[] = ".lodBias";
    size_t len = strlen(msl), helpers = 0, biases = 0, extra = 0;
    TexParamNames names = { .count = 0 };

    // the record names, from every line but the helpers' own
    for (const char *line = msl; *line; )
    {
        const char *end = strchr(line, '\n');
        size_t ll = end ? (size_t)(end - line) : strlen(line);

        if (texWrapHelperDefined(line, ll) < 0 && !texParamNamesAdd(&names, line, ll))
            goto unfenced;
        line = end ? end + 1 : line + ll;
    }

    // first pass: check every helper and every bias read, and size the result
    for (const char *line = msl; *line; )
    {
        const char *end = strchr(line, '\n');
        size_t ll = end ? (size_t)(end - line) : strlen(line);
        bool helper = false;

        int h = texWrapHelperDefined(line, ll);

        if (h >= 0)
        {
            // the signature exactly, the body on the same line
            if (strncmp(line, texWrapHelpers[h].sig, strlen(texWrapHelpers[h].sig)))
                goto unfenced;
            extra += strlen("#if gl_MGLTexWrap\n\n#else\n\n#endif") + strlen(texWrapHelpers[h].plain);
            helpers++;
            helper = true;
        }

        if (!helper && strncmp(line, "struct spvTexParam ", 19))
            for (const char *b = line; (b = strstr(b, bias)) && b < line + ll; b += sizeof bias - 1)
            {
                if (isalnum((unsigned char)b[sizeof bias - 1]) || b[sizeof bias - 1] == '_')
                    continue;
                bool record;

                if (texParamExprStart(&names, msl, b, &record) == NULL)
                    goto unfenced;
                if (!record)
                    continue;
                extra += strlen("gl_MGLLodBias()") - strlen(bias);
                biases++;
            }

        line = end ? end + 1 : line + ll;
    }

    if (helpers == 0 && biases == 0)
        goto unfenced;

    char *out = malloc(sizeof pre + len + extra + 1), *w = out;

    if (out == NULL)
        return NULL;
    memcpy(w, pre, sizeof pre - 1);
    w += sizeof pre - 1;

    for (const char *line = msl; *line; )
    {
        const char *end = strchr(line, '\n');
        size_t ll = end ? (size_t)(end - line) : strlen(line);
        int h = texWrapHelperDefined(line, ll);
        const char *plain = h >= 0 ? texWrapHelpers[h].plain : NULL;

        if (plain)
        {
            w += sprintf(w, "#if gl_MGLTexWrap\n%.*s\n#else\n%s\n#endif", (int)ll, line, plain);
        }
        else if (strncmp(line, "struct spvTexParam ", 19))
        {
            const char *from = line;

            for (const char *b = line; (b = strstr(b, bias)) && b < line + ll; b += sizeof bias - 1)
            {
                if (isalnum((unsigned char)b[sizeof bias - 1]) || b[sizeof bias - 1] == '_')
                    continue;

                bool record;
                const char *start = texParamExprStart(&names, msl, b, &record);

                if (!record)
                    continue;

                memcpy(w, from, (size_t)(start - from));    w += start - from;
                w += sprintf(w, "gl_MGLLodBias(%.*s)", (int)(b - start), start);
                from = b + sizeof bias - 1;
            }
            memcpy(w, from, (size_t)(line + ll - from));    w += line + ll - from;
        }
        else
        {
            memcpy(w, line, ll);
            w += ll;
        }

        if (end)
            *w++ = '\n';
        line = end ? end + 1 : line + ll;
    }
    *w = 0;
    return out;

unfenced:
    return strdup(msl);
}

char *parseSPIRVShaderToMetal(GLMContext ctx, Program *ptr, int stage, Spirv *sp,
                              const char *entry_override)
{
    unsigned long long start = mglBuildTimeStart();
    Spirv *in = sp ? sp : (ptr ? &ptr->spirv[stage] : NULL);
    char key[65];
    bool keyed = in && in->ir && in->size && mslCacheKey(ctx, ptr, stage, in, entry_override, key);
    MglBlob cached = { 0 };
    bool hit = keyed && mglShaderCacheGet("msl", key, &cached);
    char *msl = NULL;

    // the translation rebuilds the stage's resource lists
    if (ptr)
        mglForgetUniformSlots(ptr);

    // a damaged entry leaves state half written, which the real step then replaces
    if (hit && !mglShaderCacheVerify())
        msl = getMslResult(&cached, ptr, stage, in, entry_override);

    if (msl == NULL)
    {
        msl = spirvToMetal(ctx, ptr, stage, sp, entry_override);

        if (msl && keyed)
        {
            MglBlob b = { 0 };

            putMslResult(&b, ptr, stage, in, msl);

            if (hit && mglShaderCacheVerify())
            {
                if (b.len != cached.len - cached.at || memcmp(b.data, cached.data + cached.at, b.len))
                    MGL_ERR("MGL: shader cache: stage %d of program %u translated differently\n", stage, ptr->name);
            }
            else
                mglShaderCachePut("msl", key, &b);

            mglBlobFree(&b);
        }
    }

    mglBlobFree(&cached);
    if (ptr)
        mglBuildUniformSlots(ptr);
    mglBuildTimeAdd(MGL_BUILD_SPIRV_CROSS, start);
    return msl;
}

// A shader's own function may have the name of a built-in one: GLSL 1.10 and
// 1.20 let it define clamp or min, and any version overload them. Metal has
// functions of the same names, and a call with the same argument types then
// matches the shader's and Metal's equally well. These are the shader's
// functions with such names, which are renamed before the MSL is written.
#define MGL_MAX_RENAMED_FUNCTIONS 64

typedef struct {
    uint32_t id;
    char name[24];
} BuiltinNamedFunction;

static bool isFunction(const unsigned int *w, size_t n, uint32_t id)
{
    const uint32_t OpFunction = 54;

    for (size_t i = 5; i < n;)
    {
        uint32_t wc = w[i] >> 16, op = w[i] & 0xffff;

        if (wc == 0 || i + wc > n)
            break;

        if (op == OpFunction && wc >= 3 && w[i + 2] == id)
            return true;

        i += wc;
    }

    return false;
}

static int builtinNamedFunctions(const unsigned int *w, size_t n, BuiltinNamedFunction *out, int max)
{
    static const char *const builtins[] = {
        "abs", "acos", "acosh", "all", "any", "asin", "asinh", "atan", "atanh", "ceil", "clamp", "cos",
        "cosh", "cross", "degrees", "determinant", "distance", "dot", "exp", "exp2", "faceforward", "floor",
        "fma", "fract", "frexp", "isinf", "isnan", "ldexp", "length", "log", "log2", "max", "min", "mix",
        "modf", "normalize", "pow", "radians", "reflect", "refract", "round", "sign", "sin", "sinh",
        "smoothstep", "sqrt", "step", "tan", "tanh", "transpose", "trunc",
    };
    const uint32_t OpName = 5;
    int count = 0;

    if (w == NULL || n < 5)
        return 0;

    for (size_t i = 5; i < n && count < max;)
    {
        uint32_t wc = w[i] >> 16, op = w[i] & 0xffff;

        if (wc == 0 || i + wc > n)
            break;

        // glslang names a function by its signature, as in "clamp(f1;f1;f1;"
        if (op == OpName && wc >= 3)
        {
            const char *name = (const char *)&w[i + 2];
            size_t len = strnlen(name, (size_t)(wc - 2) * 4);
            const char *paren = memchr(name, '(', len);
            size_t base = paren ? (size_t)(paren - name) : len;

            for (size_t b = 0; b < sizeof builtins / sizeof builtins[0]; b++)
            {
                // a variable may be called min too; only functions are renamed
                if (base == strlen(builtins[b]) && !strncmp(name, builtins[b], base) && isFunction(w, n, w[i + 1]))
                {
                    out[count].id = w[i + 1];
                    snprintf(out[count].name, sizeof out[count].name, "mgl_%s", builtins[b]);
                    count++;
                    break;
                }
            }
        }

        i += wc;
    }

    return count;
}

// ---------------------------------------------------------------------------
// The coverage variant
//
// Every fragment function MGL makes can change a fragment's coverage: it
// writes [[sample_mask]] (GL's sample mask and sample coverage, GL 4.6 14.9.3,
// applied by the shader as spvSampleMaskU), and on a compatibility build it
// ends in the alpha test's discard (compatibility 17.3.2, rewriteAlphaTest in
// shaders.c). On Apple GPUs a fragment function that contains either is not
// "opaque" for hidden-surface removal, whether or not the code ever runs, so
// every layer drawn behind another cost a full-screen of held fragments
// (docs/ai/design/coverage-variant.md has the measurement).
//
// Both are fenced here with gl_MGLCoverageVariant, which is 0 unless the
// library is compiled with it defined: the stage's own library has neither,
// and functionFor:macros: (MGLRenderer.m) compiles the same MSL again with the
// macro set (MGL_FN_COVERAGE, which fragmentDrawMacros asks for), the first
// time a draw needs GL's sample mask, sample coverage or alpha test. Only text this library itself asks SPIRV-Cross for is touched;
// when a piece is not where it should be the stage is left as it was, which
// draws correctly and only misses the saving.
// ---------------------------------------------------------------------------

// True when the line starting at s, without its indent, is exactly `want`.
static bool lineIs(const char *s, const char *want, size_t *indent, size_t *len)
{
    const char *p = s;
    size_t n = strlen(want);

    while (*p == ' ' || *p == '\t')
        p++;

    if (strncmp(p, want, n) || (p[n] != '\n' && p[n] != 0))
        return false;

    *indent = (size_t)(p - s);
    *len = (size_t)(p + n - s);
    return true;
}

// The [[sample_mask]] output SPIRV-Cross adds for spvSampleMaskU when the
// shader writes no gl_SampleMask of its own: the member and its assignment
// before every return. A shader that writes gl_SampleMask keeps both (its
// mask is the application's, and the "&=" with an all-ones word changes
// nothing in the plain variant).
static bool isMaskMember(const char *line, size_t *indent, size_t *len)
{
    return lineIs(line, "uint gl_SampleMask [[sample_mask]];", indent, len);
}

static bool isMaskStore(const char *line, size_t *indent, size_t *len)
{
    const char *p = line;
    static const char tail[] = ".gl_SampleMask = spvSampleMaskU;";

    while (*p == ' ' || *p == '\t')
        p++;

    // "<stage out>.gl_SampleMask = spvSampleMaskU;"
    const char *q = p;

    while (isalnum((unsigned char)*q) || *q == '_')
        q++;

    if (q == p || strncmp(q, tail, sizeof tail - 1) || (q[sizeof tail - 1] != '\n' && q[sizeof tail - 1] != 0))
        return false;

    *indent = (size_t)(p - line);
    *len = (size_t)(q + sizeof tail - 1 - line);
    return true;
}

static char *coverageGuards(char *msl)
{
    // the alpha test's own name (MGL_ALPHA_FUNC_NAME), which only a
    // compatibility build writes; a shader cannot declare an "mgl" name
    static const char test_from[] = "if (mglAlphaTestFunc != 0)";
    static const char test_to[] = "if (" MGL_COVERAGE_MACRO " && mglAlphaTestFunc != 0)";
    static const char head[] = "#ifndef " MGL_COVERAGE_MACRO "\n#define " MGL_COVERAGE_MACRO " 0\n#endif\n";
    static const char open[] = "#if " MGL_COVERAGE_MACRO "\n";
    static const char close[] = "#endif\n";
    int members = 0, stores = 0, tests = 0;
    size_t indent, len;

    if (msl == NULL)
        return NULL;

    // count first, so a stage is either fenced whole or not at all
    for (const char *l = msl; l && *l; l = strchr(l, '\n'), l = l ? l + 1 : NULL)
    {
        if (isMaskMember(l, &indent, &len))
            members++;
        else if (isMaskStore(l, &indent, &len))
            stores++;
    }

    for (const char *t = strstr(msl, test_from); t; t = strstr(t + 1, test_from))
        tests++;

    // a shader that writes gl_SampleMask gets "&= spvSampleMaskU" in place of
    // every store (SPIRV-Cross picks one operator per entry point), so stores
    // found means it writes none
    bool mask = members == 1 && stores > 0;
    bool alpha = tests == 1;

    if (!mask && !alpha)
        return msl;

    size_t cap = strlen(msl) + sizeof head + (size_t)(1 + stores) * (sizeof open + sizeof close) +
                 sizeof test_to + 16;
    char *out = (char *)malloc(cap), *w = out;

    if (out == NULL)
        return msl;

    // the default goes after the leading pragma, ahead of any use
    const char *r = msl;

    if (!strncmp(r, "#pragma", 7))
    {
        const char *nl = strchr(r, '\n');

        r = nl ? nl + 1 : r + strlen(r);
        memcpy(w, msl, (size_t)(r - msl));
        w += r - msl;
    }

    memcpy(w, head, sizeof head - 1);
    w += sizeof head - 1;

    while (*r)
    {
        const char *nl = strchr(r, '\n');
        size_t n = nl ? (size_t)(nl - r) + 1 : strlen(r);

        if (mask && (isMaskMember(r, &indent, &len) || isMaskStore(r, &indent, &len)))
        {
            memcpy(w, open, sizeof open - 1);
            w += sizeof open - 1;
            memcpy(w, r, n);
            w += n;
            if (!nl)
                *w++ = '\n';
            memcpy(w, close, sizeof close - 1);
            w += sizeof close - 1;
        }
        else if (alpha && n >= sizeof test_from - 1 && memmem(r, n, test_from, sizeof test_from - 1))
        {
            const char *at = memmem(r, n, test_from, sizeof test_from - 1);

            memcpy(w, r, (size_t)(at - r));
            w += at - r;
            memcpy(w, test_to, sizeof test_to - 1);
            w += sizeof test_to - 1;
            memcpy(w, at + sizeof test_from - 1, n - (size_t)(at - r) - (sizeof test_from - 1));
            w += n - (size_t)(at - r) - (sizeof test_from - 1);
        }
        else
        {
            memcpy(w, r, n);
            w += n;
        }

        r += n;
    }

    *w = 0;
    free(msl);
    return out;
}

static char *spirvToMetal(GLMContext ctx, Program *ptr, int stage, Spirv *sp, const char *entry_override)
{
    const SpvId *spirv;
    size_t word_count;
    char *str_ret;
    int parse_res;

    spvc_context context = NULL;
    spvc_parsed_ir ir = NULL;
    spvc_compiler compiler_msl = NULL;
    spvc_compiler_options options = NULL;
    spvc_resources resources = NULL;
    const spvc_reflected_resource *list = NULL;
    const char *result = NULL;
    BuiltinNamedFunction renamed[MGL_MAX_RENAMED_FUNCTIONS];
    int renamed_count = 0;
    size_t count;
    size_t i;
    unsigned int *lowered = NULL;
    size_t lowered_count = 0;
    char *merged_removed[32], *merged_kept[32];
    int merged_count = 0;
    unsigned int atomic_ids[MAX_ATOMIC_COUNTER_BUFFER_BINDINGS];
    unsigned int atomic_bindings[MAX_ATOMIC_COUNTER_BUFFER_BINDINGS];
    int atomic_blocks = 0;

    if (sp == NULL)
        sp = &ptr->spirv[stage];

    spirv = sp->ir;
    word_count = sp->size;

    // the second of these used to check spirv again rather than the size
    if (spirv == NULL || word_count == 0)
    {
        MGL_ERR("MGL Error: %s: stage %d has no SPIR-V to translate\n", __FUNCTION__, stage);
        ERROR_RETURN_VALUE(GL_INVALID_OPERATION, NULL);
    }

    // Create context.
    if (spvc_context_create(&context) != SPVC_SUCCESS || context == NULL)
    {
        MGL_ERR("MGL Error: could not create a SPIRV-Cross context\n");

        ERROR_RETURN_VALUE(GL_OUT_OF_MEMORY, NULL);
    }

    // Set debug callback.
    spvc_context_set_error_callback(context, error_callback, ctx);

    // Metal can only count atomically inside a buffer, so the counters are
    // moved into one before SPIRV-Cross sees them.
    atomic_blocks = mglLowerAtomicCounters(spirv, word_count, &lowered, &lowered_count,
                                           atomic_ids, atomic_bindings,
                                           MAX_ATOMIC_COUNTER_BUFFER_BINDINGS);

    // GL 4.6 section 7.3: a stage with more counters, or more counter buffers,
    // than its limits does not link
    if (atomic_blocks > 0)
    {
        GLuint max_counters = STATE_VAR(max_compute_atomic_counters);
        GLuint max_buffers = STATE_VAR(max_compute_atomic_counter_buffers);

        switch (stage)
        {
            case _VERTEX_SHADER:
                max_counters = STATE_VAR(max_vertex_atomic_counters);
                max_buffers = STATE_VAR(max_vertex_atomic_counter_buffers);
                break;
            case _TESS_CONTROL_SHADER:
                max_counters = STATE_VAR(max_tess_control_atomic_counters);
                max_buffers = STATE_VAR(max_tess_control_atomic_counter_buffers);
                break;
            case _TESS_EVALUATION_SHADER:
                max_counters = STATE_VAR(max_tess_evaluation_atomic_counters);
                max_buffers = STATE_VAR(max_tess_evaluation_atomic_counter_buffers);
                break;
            case _GEOMETRY_SHADER:
                max_counters = STATE_VAR(max_geometry_atomic_counters);
                max_buffers = STATE_VAR(max_geometry_atomic_counter_buffers);
                break;
            case _FRAGMENT_SHADER:
                max_counters = STATE_VAR(max_fragment_atomic_counters);
                max_buffers = STATE_VAR(max_fragment_atomic_counter_buffers);
                break;
        }

        if ((GLuint)atomic_blocks > max_buffers ||
            (GLuint)mglCountAtomicCounters(spirv, word_count) > max_counters)
        {
            MGL_ERR("MGL Error: stage %d has more atomic counters than it is allowed\n", stage);
            free(lowered);
            spvc_context_destroy(context);
            return NULL;
        }
    }

    {
        const unsigned int *src = atomic_blocks > 0 ? lowered : spirv;
        size_t n = atomic_blocks > 0 ? lowered_count : word_count;
        unsigned int *zeroed = NULL;
        size_t zeroed_count = 0;

        // GL's gl_InstanceID starts at zero, Metal's at the base instance. The
        // tessellation path runs the vertex stage as compute, where it has none.
        if (stage == _VERTEX_SHADER && !ptr->tess.active &&
            mglZeroBaseInstance(src, n, &zeroed, &zeroed_count))
        {
            src = zeroed;
            n = zeroed_count;
        }

        if (stage == _VERTEX_SHADER && ptr->attrib_bind_count > 0 && ptr->shader_slots[stage] &&
            ptr->shader_slots[stage]->src)
        {
            const char *bind_names[32];
            unsigned bind_locs[32];
            unsigned int *folded = NULL;
            size_t folded_count = 0;

            int nb = 0;

            // layout(location) wins over glBindAttribLocation
            for (GLint b = 0; b < ptr->attrib_bind_count; b++)
            {
                if (explicitLayout(ptr->shader_slots[stage]->src, ptr->attrib_binds[b].name, "location", "in") != -1)
                    continue;
                bind_names[nb] = ptr->attrib_binds[b].name;
                bind_locs[nb++] = ptr->attrib_binds[b].location;
            }

            merged_count = mglMergeAliasedInputs(src, n, bind_names, bind_locs, nb,
                                                 &folded, &folded_count, merged_removed, merged_kept, 32);
            if (merged_count > 0)
            {
                free(zeroed);
                src = zeroed = folded;
                n = folded_count;
            }
        }

        renamed_count = builtinNamedFunctions(src, n, renamed, MGL_MAX_RENAMED_FUNCTIONS);
        parse_res = spvc_context_parse_spirv(context, src, n, &ir);
        free(zeroed);
    }

    free(lowered);
    lowered = NULL;

    if (parse_res != SPVC_SUCCESS)
    {
        MGL_ERR("MGL Error: SPIR-V parse failed for stage %d: %s\n", stage,
                spvc_context_get_last_error_string(context));
        spvc_context_destroy(context);

        ERROR_RETURN_VALUE(GL_INVALID_OPERATION, NULL);
    }

    // Hand it off to a compiler instance and give it ownership of the IR.
    if (spvc_context_create_compiler(context, SPVC_BACKEND_MSL, ir, SPVC_CAPTURE_MODE_TAKE_OWNERSHIP, &compiler_msl) != SPVC_SUCCESS
        || compiler_msl == NULL)
    {
        MGL_ERR("MGL Error: could not create an MSL compiler for stage %d: %s\n", stage,
                spvc_context_get_last_error_string(context));
        spvc_context_destroy(context);

        ERROR_RETURN_VALUE(GL_INVALID_OPERATION, NULL);
    }

    for (int r = 0; r < renamed_count; r++)
        spvc_compiler_set_name(compiler_msl, renamed[r].id, renamed[r].name);

    // Metal has no cull distance and SPIRV-Cross's MSL backend writes broken
    // code for it, so the builtin never reaches the output. MGL culls in the
    // geometry path's compute pass instead. The stages ahead of the tessellator
    // only write a buffer the next stage reads, so they keep it.
    if (!(ptr->tess.active && (stage == _VERTEX_SHADER || stage == _TESS_CONTROL_SHADER)))
        spvc_compiler_mask_stage_output_by_builtin(compiler_msl, SpvBuiltInCullDistance);

    // a layer or viewport written ahead of the tessellator goes nowhere
    if (ptr->tess.active && stage == _VERTEX_SHADER)
    {
        spvc_compiler_mask_stage_output_by_builtin(compiler_msl, SpvBuiltInLayer);
        spvc_compiler_mask_stage_output_by_builtin(compiler_msl, SpvBuiltInViewportIndex);
    }

    // ERROR_CHECK_RETURN_VALUE(spvc_compiler_msl_add_discrete_descriptor_set(compiler_msl, 3) == SPVC_SUCCESS, GL_INVALID_OPERATION, NULL);
    if (spvc_compiler_msl_add_discrete_descriptor_set(compiler_msl, 3) != SPVC_SUCCESS) {
        MGL_ERR("MGL Error: spvc_compiler_msl_add_discrete_descriptor_set failed\n");
        { spvc_context_destroy(context); ERROR_RETURN_VALUE(GL_INVALID_OPERATION, NULL); }
    }

    // Modify options.
    // ERROR_CHECK_RETURN_VALUE(spvc_compiler_create_compiler_options(compiler_msl, &options) == SPVC_SUCCESS, GL_INVALID_OPERATION, NULL);
    if (spvc_compiler_create_compiler_options(compiler_msl, &options) != SPVC_SUCCESS) {
        MGL_ERR("MGL Error: spvc_compiler_create_compiler_options failed\n");
        { spvc_context_destroy(context); ERROR_RETURN_VALUE(GL_INVALID_OPERATION, NULL); }
    }

    // levels MGL's own tessellator reads keep their float precision
    if (stage == _TESS_CONTROL_SHADER && ptr && ptr->tess.general)
        spvc_compiler_options_set_bool(options, SPVC_COMPILER_OPTION_MSL_FLOAT_TESS_FACTORS, SPVC_TRUE);

    // texture state Metal samplers cannot hold
    {
        bool own_slot = stage == _FRAGMENT_SHADER || stage == _COMPUTE_SHADER;

        spvc_compiler_options_set_bool(options, SPVC_COMPILER_OPTION_MSL_TEXTURE_PARAMS, SPVC_TRUE);
        spvc_compiler_options_set_uint(options, SPVC_COMPILER_OPTION_MSL_TEXTURE_PARAMS_BUFFER_INDEX,
                                       own_slot ? MGL_TEX_PARAM_MSL_SLOT : MGL_VERTEX_TEX_PARAM_MSL_SLOT);
        spvc_compiler_options_set_bool(options, SPVC_COMPILER_OPTION_MSL_SPARSE_IMAGE_GUARDS, SPVC_TRUE);
    }

    if (stage == _FRAGMENT_SHADER)
    {
        spvc_compiler_options_set_uint(options, SPVC_COMPILER_OPTION_MSL_POINT_COORD_FLIP_BUFFER_INDEX,
                                       MGL_POINT_COORD_FLIP_MSL_SLOT);
        spvc_compiler_options_set_uint(options, SPVC_COMPILER_OPTION_MSL_SAMPLE_MASK_BUFFER_INDEX,
                                       MGL_SAMPLE_MASK_MSL_SLOT);
    }

    spvc_compiler_options_set_bool(options, SPVC_COMPILER_OPTION_MSL_MS_STORAGE_IMAGE_LAYERS, SPVC_TRUE);

    if (stage == _FRAGMENT_SHADER && ptr && ptr->building_fs_sample_rate)
        spvc_compiler_options_set_bool(options, SPVC_COMPILER_OPTION_MSL_FORCE_SAMPLE_RATE_SHADING, SPVC_TRUE);

    // A program with no fragment stage can only be drawn with the raster off,
    // and Metal wants a vertex function that returns nothing for that.
    if (stage != _FRAGMENT_SHADER && stage != _COMPUTE_SHADER && ptr &&
        ((ptr->shader_slots[_FRAGMENT_SHADER] == NULL && !ptr->building_vs_raster) || ptr->building_vs_noraster))
    {
        if (spvc_compiler_options_set_bool(options, SPVC_COMPILER_OPTION_MSL_DISABLE_RASTERIZATION, SPVC_TRUE) != SPVC_SUCCESS) {
            MGL_ERR("MGL Error: spvc_compiler_options_set_bool(SPVC_COMPILER_OPTION_MSL_DISABLE_RASTERIZATION) failed\n");
            { spvc_context_destroy(context); ERROR_RETURN_VALUE(GL_INVALID_OPERATION, NULL); }
        }
    }

    // ERROR_CHECK_RETURN_VALUE(spvc_compiler_options_set_bool(options, SPVC_COMPILER_OPTION_MSL_ARGUMENT_BUFFERS, SPVC_FALSE) == SPVC_SUCCESS, GL_INVALID_OPERATION, NULL);
    if (spvc_compiler_options_set_bool(options, SPVC_COMPILER_OPTION_MSL_ARGUMENT_BUFFERS, SPVC_FALSE) != SPVC_SUCCESS) {
        MGL_ERR("MGL Error: spvc_compiler_options_set_bool(SPVC_COMPILER_OPTION_MSL_ARGUMENT_BUFFERS) failed\n");
        { spvc_context_destroy(context); ERROR_RETURN_VALUE(GL_INVALID_OPERATION, NULL); }
    }

    // ERROR_CHECK_RETURN_VALUE(spvc_compiler_options_set_uint(options, SPVC_COMPILER_OPTION_MSL_VERSION, SPVC_MAKE_MSL_VERSION(3,2,0)) == SPVC_SUCCESS, GL_INVALID_OPERATION, NULL);
    if (spvc_compiler_options_set_uint(options, SPVC_COMPILER_OPTION_MSL_VERSION, SPVC_MAKE_MSL_VERSION(3,2,0)) != SPVC_SUCCESS) {
        MGL_ERR("MGL Error: spvc_compiler_options_set_uint(SPVC_COMPILER_OPTION_MSL_VERSION) failed\n");
        { spvc_context_destroy(context); ERROR_RETURN_VALUE(GL_INVALID_OPERATION, NULL); }
    }

    // a variable read before it is written reads zero, as most GL drivers
    // give it; Metal leaves it holding anything
    spvc_compiler_options_set_bool(options, SPVC_COMPILER_OPTION_FORCE_ZERO_INITIALIZED_VARIABLES, SPVC_TRUE);

    // a samplerBuffer or imageBuffer is Metal's own texture_buffer, which
    // aliases the MTLBuffer rather than copying it into a 2D texture
    spvc_compiler_options_set_bool(options, SPVC_COMPILER_OPTION_MSL_TEXTURE_BUFFER_NATIVE, SPVC_TRUE);
    spvc_compiler_options_set_uint(options, SPVC_COMPILER_OPTION_MSL_BUFFER_SIZE_BUFFER_INDEX, MGL_BUFFER_SIZES_MSL_SLOT);

    // A fragment shader that reads gl_CullDistance gets it from the stage that
    // rasterises, one plain varying per element, since the builtin itself is
    // kept in a local there. Behind a geometry stage that is the vertex
    // function drawing what it wrote, which is built in the compute slot.
    if (ptr && ptr->shader_slots[_FRAGMENT_SHADER] &&
        ((stage == _VERTEX_SHADER && !ptr->shader_slots[_TESS_EVALUATION_SHADER] && !ptr->geom_shader) ||
         (stage == _TESS_EVALUATION_SHADER && !ptr->geom_shader) ||
         (stage == _COMPUTE_SHADER && ptr->geom_shader &&
          spvc_compiler_get_execution_model(compiler_msl) == SpvExecutionModelVertex)))
    {
        Shader *fs = ptr->shader_slots[_FRAGMENT_SHADER];
        const char *fsrc = fs->pp_src ? fs->pp_src : fs->src;

        if (fsrc && strstr(fsrc, "gl_CullDistance"))
            spvc_compiler_options_set_bool(options, SPVC_COMPILER_OPTION_MSL_CULL_DISTANCE_VARYINGS, SPVC_TRUE);
    }

    // GL clips z to [-1,1]; Metal clips to [0,1]. Without this the whole near
    // half of every GL projection is thrown away before rasterisation.
    if (spvc_compiler_options_set_bool(options, SPVC_COMPILER_OPTION_FIXUP_DEPTH_CONVENTION, SPVC_TRUE) != SPVC_SUCCESS) {
        MGL_ERR("MGL Error: spvc_compiler_options_set_bool(SPVC_COMPILER_OPTION_FIXUP_DEPTH_CONVENTION) failed\n");
        { spvc_context_destroy(context); ERROR_RETURN_VALUE(GL_INVALID_OPERATION, NULL); }
    }

    // glClipControl can ask for clip z from 0 to 1, so the fix-up above is
    // fenced under SPV_CLIP_ZERO_TO_ONE, renamed gl_MGLClipZeroToOne by
    // mglFenceMsl (see functionFor:macros: in MGLRenderer.m)
    spvc_compiler_options_set_bool(options, SPVC_COMPILER_OPTION_MSL_RUNTIME_CLIP_DEPTH, SPVC_TRUE);

    // Metal has no double. SPIRV-Cross carries every double as three floats
    // that add up to it, which is close enough for GL's fp64 rules.
    if (spvc_compiler_options_set_uint(options, SPVC_COMPILER_OPTION_MSL_FP64_MODE, MGL_FP64_MODE) != SPVC_SUCCESS) {
        MGL_ERR("MGL Error: spvc_compiler_options_set_uint(SPVC_COMPILER_OPTION_MSL_FP64_MODE) failed\n");
        { spvc_context_destroy(context); ERROR_RETURN_VALUE(GL_INVALID_OPERATION, NULL); }
    }

    // GL is happy for a fragment shader to write a vec3 into an RGBA target and
    // fills alpha in itself. Metal refuses the pipeline outright, so the output
    // gets padded out to four components here.
    if (spvc_compiler_options_set_bool(options, SPVC_COMPILER_OPTION_MSL_PAD_FRAGMENT_OUTPUT_COMPONENTS, SPVC_TRUE) != SPVC_SUCCESS) {
        MGL_ERR("MGL Error: spvc_compiler_options_set_bool(SPVC_COMPILER_OPTION_MSL_PAD_FRAGMENT_OUTPUT_COMPONENTS) failed\n");
        { spvc_context_destroy(context); ERROR_RETURN_VALUE(GL_INVALID_OPERATION, NULL); }
    }

    // 1D textures live in Metal as 2D ones (see createMTLTextureFromGLTexture)
    if (spvc_compiler_options_set_bool(options, SPVC_COMPILER_OPTION_MSL_TEXTURE_1D_AS_2D, SPVC_TRUE) != SPVC_SUCCESS) {
        MGL_ERR("MGL Error: spvc_compiler_options_set_bool(SPVC_COMPILER_OPTION_MSL_TEXTURE_1D_AS_2D) failed\n");
        { spvc_context_destroy(context); ERROR_RETURN_VALUE(GL_INVALID_OPERATION, NULL); }
    }

    // The buffers the geometry emulation uses have to sit above whatever the
    // vertex descriptor and the uniform blocks are using, or the attribute
    // fetch and the capture write end up in the same Metal slot.
    // Same collision as the geometry buffers: the capture blocks must not land
    // where the vertex descriptor is already fetching attributes.
    if (stage == _VERTEX_SHADER)
    {
        for (int b = 0; b < MGL_XFB_MAX_BUFFERS; b++)
        {
            spvc_msl_resource_binding rb;

            spvc_msl_resource_binding_init(&rb);
            rb.stage = SpvExecutionModelVertex;
            rb.desc_set = MGL_INTERNAL_SET;
            rb.binding = MGL_XFB_FIRST_BINDING + b;
            rb.msl_buffer = MGL_XFB_FIRST_MSL_SLOT + b;

            spvc_compiler_msl_add_resource_binding(compiler_msl, &rb);
        }
    }

    if (ptr->geom_shader && stage != _TESS_EVALUATION_SHADER)
    {
        static const struct { unsigned binding, msl; } pins[] = {
            { MGL_GS_IN_BINDING,    MGL_GS_IN_MSL_SLOT },
            { MGL_GS_OUT_BINDING,   MGL_GS_OUT_MSL_SLOT },
            { MGL_GS_INDEX_BINDING, MGL_GS_INDEX_MSL_SLOT },
        };

        for (size_t b = 0; b < sizeof(pins) / sizeof(pins[0]); b++)
        {
            spvc_msl_resource_binding rb;

            spvc_msl_resource_binding_init(&rb);

            // storage buffers were moved to their own descriptor set above
            rb.stage = spvc_compiler_get_execution_model(compiler_msl);
            rb.desc_set = MGL_INTERNAL_SET;
            rb.binding = pins[b].binding;
            rb.msl_buffer = pins[b].msl;

            spvc_compiler_msl_add_resource_binding(compiler_msl, &rb);
        }
    }

    // With a geometry shader in the way, the vertex stage only fills a buffer.
    // Metal wants a vertex function that rasterises nothing to return void,
    // which is what this asks SPIRV-Cross for.
    if (ptr->geom_shader &&
        (ptr->tess.active ? stage == _TESS_EVALUATION_SHADER : stage == _VERTEX_SHADER))
        spvc_compiler_options_set_bool(options, SPVC_COMPILER_OPTION_MSL_DISABLE_RASTERIZATION, SPVC_TRUE);

    // Tessellation. Metal has the tessellator but reaches it differently: the
    // vertex and control stages run as compute and hand their results to the
    // evaluation stage, which becomes the vertex function of the draw. A
    // control shader only ever runs that way, even linked on its own into a
    // separable program.
    if (ptr->tess.active || stage == _TESS_CONTROL_SHADER)
    {
        // Every buffer between these stages is read as a plain struct, so a
        // location shared through component= needs no packing on either side.
        if (stage == _VERTEX_SHADER || stage == _TESS_CONTROL_SHADER || stage == _TESS_EVALUATION_SHADER)
            spvc_compiler_options_set_bool(options, SPVC_COMPILER_OPTION_MSL_PLAIN_TESSELLATION_IO, SPVC_TRUE);

        switch (stage)
        {
            case _VERTEX_SHADER:
                spvc_compiler_options_set_bool(options, SPVC_COMPILER_OPTION_MSL_VERTEX_FOR_TESSELLATION, SPVC_TRUE);
                spvc_compiler_options_set_bool(options, SPVC_COMPILER_OPTION_MSL_CAPTURE_OUTPUT_TO_BUFFER, SPVC_TRUE);
                spvc_compiler_options_set_uint(options, SPVC_COMPILER_OPTION_MSL_SHADER_OUTPUT_BUFFER_INDEX, MGL_TESS_VERTEX_OUT_INDEX);
                // gl_VertexID comes from the element buffer, or from a run of 0, 1, 2... when unindexed
                spvc_compiler_options_set_uint(options, SPVC_COMPILER_OPTION_MSL_VERTEX_INDEX_TYPE, SPVC_MSL_INDEX_TYPE_UINT32);
                spvc_compiler_options_set_uint(options, SPVC_COMPILER_OPTION_MSL_SHADER_INDEX_BUFFER_INDEX, MGL_TESS_INDEX_INDEX);
                break;

            case _TESS_CONTROL_SHADER:
                // triangle patches get a smaller factor struct than quads, and
                // the control shader's SPIR-V never says which this is
                if (ptr->tess.patch_kind)
                    spvc_compiler_set_execution_mode(compiler_msl, (SpvExecutionMode)ptr->tess.patch_kind);

                spvc_compiler_options_set_bool(options, SPVC_COMPILER_OPTION_MSL_MULTI_PATCH_WORKGROUP, SPVC_TRUE);
                spvc_compiler_options_set_bool(options, SPVC_COMPILER_OPTION_MSL_CAPTURE_OUTPUT_TO_BUFFER, SPVC_TRUE);
                spvc_compiler_options_set_uint(options, SPVC_COMPILER_OPTION_MSL_SHADER_INPUT_BUFFER_INDEX, MGL_TESS_VERTEX_OUT_INDEX);
                spvc_compiler_options_set_uint(options, SPVC_COMPILER_OPTION_MSL_SHADER_OUTPUT_BUFFER_INDEX, MGL_TESS_CONTROL_OUT_INDEX);
                spvc_compiler_options_set_uint(options, SPVC_COMPILER_OPTION_MSL_SHADER_PATCH_OUTPUT_BUFFER_INDEX, MGL_TESS_PATCH_OUT_INDEX);
                spvc_compiler_options_set_uint(options, SPVC_COMPILER_OPTION_MSL_SHADER_TESS_FACTOR_OUTPUT_BUFFER_INDEX, MGL_TESS_LEVEL_INDEX);
                spvc_compiler_options_set_uint(options, SPVC_COMPILER_OPTION_MSL_INDIRECT_PARAMS_BUFFER_INDEX, MGL_TESS_PARAMS_INDEX);
                break;

            case _TESS_EVALUATION_SHADER:
                spvc_compiler_options_set_bool(options, SPVC_COMPILER_OPTION_MSL_RAW_BUFFER_TESE_INPUT, SPVC_TRUE);
                declareTessInterface(compiler_msl, ptr, stage);
                spvc_compiler_options_set_uint(options, SPVC_COMPILER_OPTION_MSL_SHADER_INPUT_BUFFER_INDEX, MGL_TESS_CONTROL_OUT_INDEX);
                spvc_compiler_options_set_uint(options, SPVC_COMPILER_OPTION_MSL_SHADER_PATCH_INPUT_BUFFER_INDEX, MGL_TESS_PATCH_OUT_INDEX);
                spvc_compiler_options_set_uint(options, SPVC_COMPILER_OPTION_MSL_SHADER_TESS_FACTOR_OUTPUT_BUFFER_INDEX, MGL_TESS_LEVEL_INDEX);
                spvc_compiler_options_set_bool(options, SPVC_COMPILER_OPTION_MSL_TESS_DOMAIN_ORIGIN_LOWER_LEFT,
                                               ptr->tess.lower_left ? SPVC_TRUE : SPVC_FALSE);

                // the evaluation shader's SPIR-V does not say how many control
                // points a patch has; that is the control shader's business
                if (ptr->tess.out_control_points)
                    spvc_compiler_set_execution_mode_with_arguments(compiler_msl,
                        SpvExecutionModeOutputVertices, ptr->tess.out_control_points, 0, 0);
                break;
        }
    }

    // A shader that reads textures by handle gets them through tables of its
    // own, one descriptor set each, which Metal sees as argument buffers
    ptr->bindless[stage].count = 0;
    {
        static const spvc_resource_type kinds[] = {
            SPVC_RESOURCE_TYPE_SEPARATE_IMAGE, SPVC_RESOURCE_TYPE_SEPARATE_SAMPLERS, SPVC_RESOURCE_TYPE_STORAGE_IMAGE
        };
        spvc_resources br;

        if (spvc_compiler_create_shader_resources(compiler_msl, &br) == SPVC_SUCCESS)
        {
            for (size_t k = 0; k < sizeof(kinds) / sizeof(kinds[0]); k++)
            {
                const spvc_reflected_resource *list = NULL;
                size_t count = 0;

                if (spvc_resources_get_resource_list_for_type(br, kinds[k], &list, &count) != SPVC_SUCCESS)
                    continue;

                for (size_t r = 0; r < count; r++)
                {
                    MglBindlessSets *bs = &ptr->bindless[stage];

                    if (strncmp(list[r].name, "mglBindless", 11) != 0)
                        continue;

                    if (bs->count >= MGL_BINDLESS_MAX_SETS)
                    {
                        MGL_ERR("MGL Error: this shader reads more kinds of texture by handle than MGL can bind\n");
                        { spvc_context_destroy(context); ERROR_RETURN_VALUE(GL_INVALID_OPERATION, NULL); }
                    }

                    unsigned set = spvc_compiler_get_decoration(compiler_msl, list[r].id, SpvDecorationDescriptorSet);
                    spvc_msl_resource_binding rb;

                    bs->slot[bs->count] = MGL_BINDLESS_FIRST_MSL_SLOT + bs->count;
                    bs->is_sampler[bs->count] = kinds[k] == SPVC_RESOURCE_TYPE_SEPARATE_SAMPLERS;

                    spvc_msl_resource_binding_init(&rb);
                    rb.stage = spvc_compiler_get_execution_model(compiler_msl);
                    rb.desc_set = set;
                    rb.binding = SPVC_MSL_ARGUMENT_BUFFER_BINDING;
                    rb.msl_buffer = bs->slot[bs->count];
                    spvc_compiler_msl_add_resource_binding(compiler_msl, &rb);
                    spvc_compiler_msl_set_argument_buffer_device_address_space(compiler_msl, set, SPVC_TRUE);
                    bs->count++;
                }
            }
        }

        if (ptr->bindless[stage].count > 0)
        {
            spvc_compiler_options_set_bool(options, SPVC_COMPILER_OPTION_MSL_ARGUMENT_BUFFERS, SPVC_TRUE);
            spvc_compiler_options_set_uint(options, SPVC_COMPILER_OPTION_MSL_ARGUMENT_BUFFERS_TIER, 1);
            spvc_compiler_msl_add_discrete_descriptor_set(compiler_msl, 0);
            spvc_compiler_msl_add_discrete_descriptor_set(compiler_msl, 1);
        }
    }

    // more sampled textures than Metal has sampler slots: one argument buffer
    ptr->tex_table[stage] = 0;
    GLuint table_tex_id[MGL_TEX_PARAM_SLOTS], table_smp_id[MGL_TEX_PARAM_SLOTS];
    if (ptr->bindless[stage].count == 0)
    {
        spvc_resources tr = NULL;
        const spvc_reflected_resource *list = NULL;
        size_t count = 0;
        GLuint sizes[MGL_TEX_PARAM_SLOTS], total = 0;

        spvc_set active = NULL;

        if (spvc_compiler_get_active_interface_variables(compiler_msl, &active) == SPVC_SUCCESS &&
            spvc_compiler_create_shader_resources_for_active_variables(compiler_msl, &tr, active) == SPVC_SUCCESS &&
            spvc_resources_get_resource_list_for_type(tr, SPVC_RESOURCE_TYPE_SAMPLED_IMAGE, &list, &count) == SPVC_SUCCESS)
        {
            for (size_t r = 0; r < count && r < MGL_TEX_PARAM_SLOTS; r++)
            {
                spvc_type t = spvc_compiler_get_type_handle(compiler_msl, list[r].type_id);

                sizes[r] = spvc_type_get_num_array_dimensions(t) ? spvc_type_get_array_dimension(t, 0) : 1;
                total += sizes[r] ? sizes[r] : 1;
            }
        }

        if (total > MGL_METAL_SAMPLERS && MGL_TEX_TABLE_FIRST_ID + total <= MGL_TEX_PARAM_SLOTS)
        {
            GLuint next = MGL_TEX_TABLE_FIRST_ID;
            spvc_msl_resource_binding rb;

            for (size_t r = 0; r < count; r++)
            {
                spvc_msl_resource_binding_2 tb;

                spvc_compiler_set_decoration(compiler_msl, list[r].id, SpvDecorationDescriptorSet, MGL_TEX_TABLE_SET);
                spvc_compiler_set_decoration(compiler_msl, list[r].id, SpvDecorationBinding, (unsigned)r);

                table_tex_id[r] = next;
                table_smp_id[r] = next + total;
                next += sizes[r];

                // an array in an argument buffer is as long as count says
                spvc_msl_resource_binding_init_2(&tb);
                tb.stage = spvc_compiler_get_execution_model(compiler_msl);
                tb.desc_set = MGL_TEX_TABLE_SET;
                tb.binding = (unsigned)r;
                tb.count = sizes[r];
                tb.msl_texture = table_tex_id[r];
                tb.msl_sampler = table_smp_id[r];
                spvc_compiler_msl_add_resource_binding_2(compiler_msl, &tb);
            }

            spvc_msl_resource_binding_init(&rb);
            rb.stage = spvc_compiler_get_execution_model(compiler_msl);
            rb.desc_set = MGL_TEX_TABLE_SET;
            rb.binding = SPVC_MSL_ARGUMENT_BUFFER_BINDING;
            rb.msl_buffer = MGL_TEX_TABLE_MSL_SLOT;
            spvc_compiler_msl_add_resource_binding(compiler_msl, &rb);

            spvc_compiler_options_set_bool(options, SPVC_COMPILER_OPTION_MSL_ARGUMENT_BUFFERS, SPVC_TRUE);
            spvc_compiler_options_set_uint(options, SPVC_COMPILER_OPTION_MSL_ARGUMENT_BUFFERS_TIER, 1);
            for (unsigned set = 0; set < MGL_TEX_TABLE_SET; set++)
                spvc_compiler_msl_add_discrete_descriptor_set(compiler_msl, set);

            ptr->tex_table[stage] = 2 * total;
        }
    }

    // Metal gives a stage 31 buffer slots. Past a handful of plain uniforms
    // they share one, as a table of pointers to them.
    sp->plain_table = GL_FALSE;
    {
        spvc_resources pr = NULL;
        const spvc_reflected_resource *pl = NULL;
        size_t plain = 0, blocks = 0, n = 0;

        if (spvc_compiler_create_shader_resources(compiler_msl, &pr) == SPVC_SUCCESS)
        {
            if (spvc_resources_get_resource_list_for_type(pr, SPVC_RESOURCE_TYPE_UNIFORM_CONSTANT, &pl, &n) == SPVC_SUCCESS)
                plain = n;
            if (spvc_resources_get_resource_list_for_type(pr, SPVC_RESOURCE_TYPE_UNIFORM_BUFFER, &pl, &n) == SPVC_SUCCESS)
                blocks += n;
            if (spvc_resources_get_resource_list_for_type(pr, SPVC_RESOURCE_TYPE_STORAGE_BUFFER, &pl, &n) == SPVC_SUCCESS)
                blocks += n;
        }

        if (plain > 8 && plain + blocks > 16)
        {
            spvc_compiler_options_set_uint(options, SPVC_COMPILER_OPTION_MSL_PLAIN_UNIFORM_TABLE_INDEX,
                                           MGL_PLAIN_TABLE_MSL_SLOT);
            sp->plain_table = GL_TRUE;
        }
    }

    //ERROR_CHECK_RETURN_VALUE(spvc_compiler_options_set_uint(options, SPVC_COMPILER_OPTION_GLSL_VERSION, 4.5) == SPVC_SUCCESS, GL_INVALID_OPERATION, NULL);
    // ERROR_CHECK_RETURN_VALUE(spvc_compiler_install_compiler_options(compiler_msl, options) == SPVC_SUCCESS, GL_INVALID_OPERATION, NULL);
    if (spvc_compiler_install_compiler_options(compiler_msl, options) != SPVC_SUCCESS) {
        MGL_ERR("MGL Error: spvc_compiler_install_compiler_options failed\n");
        { spvc_context_destroy(context); ERROR_RETURN_VALUE(GL_INVALID_OPERATION, NULL); }
    }

    // GL 4.6 section 11.1.1: a declared location wins, then one the
    // application bound, and whatever is left gets the lowest free slots.
    // glslang's own numbering knows nothing of the middle rule, and can put an
    // undeclared input on top of a declared one.
    // By what the shader is, not which slot it was built for: the cull and
    // capture passes are vertex shaders too, reading the same attributes.
    {
        SpvExecutionModel model = spvc_compiler_get_execution_model(compiler_msl);

        if (model == SpvExecutionModelVertex && stage != _TESS_EVALUATION_SHADER)
            assignPipeLocations(ptr, compiler_msl, _VERTEX_SHADER);
        else if (model == SpvExecutionModelFragment)
            assignPipeLocations(ptr, compiler_msl, _FRAGMENT_SHADER);
    }

    // GL numbers uniform blocks and storage blocks separately, but glslang puts
    // both in descriptor set 0 with their GL binding, so a UBO and an SSBO that
    // share a number look like one resource. SPIRV-Cross then aliases them into
    // a single Metal buffer and Metal rejects the cast between constant and
    // device. Moving storage buffers to their own set keeps them apart.
    {
        spvc_resources pre_resources;

        if (spvc_compiler_create_shader_resources(compiler_msl, &pre_resources) == SPVC_SUCCESS)
        {
            const spvc_reflected_resource *sb_list = NULL;
            size_t sb_count = 0;

            if (spvc_resources_get_resource_list_for_type(pre_resources, SPVC_RESOURCE_TYPE_STORAGE_BUFFER,
                                                          &sb_list, &sb_count) == SPVC_SUCCESS)
            {
                for (size_t sb = 0; sb < sb_count; sb++)
                {
                    // atomic counters became storage blocks in a set of their
                    // own, and share binding numbers with the real ones
                    if (strncmp(sb_list[sb].name, "MglAtomicCounters", 17) == 0 ||
                        strncmp(sb_list[sb].name, "mglAtomic", 9) == 0)
                        continue;

                    // MGL's own blocks get a set apart from the application's,
                    // whose binding numbers may be anything
                    spvc_compiler_set_decoration(compiler_msl, sb_list[sb].id, SpvDecorationDescriptorSet,
                                                 strncmp(sb_list[sb].name, "Mgl", 3) == 0 ? MGL_INTERNAL_SET : 1);
                }
            }
        }
    }

    
    // What the domain looks like is in the execution modes, and the render
    // pipeline has to be told the same thing Metal's tessellator will do.
    if (ptr->tess.active)
    {
        const SpvExecutionMode *modes = NULL;
        size_t mode_count = 0;

        if (stage == _TESS_CONTROL_SHADER)
            ptr->tess.out_control_points =
                spvc_compiler_get_execution_mode_argument(compiler_msl, SpvExecutionModeOutputVertices);

        if (spvc_compiler_get_execution_modes(compiler_msl, &modes, &mode_count) == SPVC_SUCCESS)
        {
            for (size_t m = 0; m < mode_count; m++)
            {
                switch (modes[m])
                {
                    case SpvExecutionModeTriangles:
                    case SpvExecutionModeQuads:
                    case SpvExecutionModeIsolines:
                        if (stage == _TESS_EVALUATION_SHADER)
                            ptr->tess.patch_kind = modes[m];
                        break;

                    case SpvExecutionModeSpacingEqual:
                    case SpvExecutionModeSpacingFractionalEven:
                    case SpvExecutionModeSpacingFractionalOdd:
                        ptr->tess.partition = modes[m];
                        break;

                    case SpvExecutionModeVertexOrderCw:
                    case SpvExecutionModeVertexOrderCcw:
                        ptr->tess.winding = modes[m];
                        break;

                    case SpvExecutionModePointMode:
                        ptr->tess.point_mode = GL_TRUE;
                        break;

                    default:
                        break;
                }
            }
        }
    }

    // create an entry point for metal based on the shader type and name
    char entry_point[128];

    // Taken from the module rather than from the GL stage: a geometry shader
    // arrives here as a compute module, because Metal has no geometry stage.
    SpvExecutionModel model = spvc_compiler_get_execution_model(compiler_msl);

    if (entry_override)
    {
        snprintf(entry_point, sizeof(entry_point), "%s", entry_override);
    }
    else
    {
        // the same name every run, so the Metal source is too and Metal's cache finds it
        switch(stage)
        {
            case _VERTEX_SHADER: snprintf(entry_point, sizeof(entry_point), "mgl_vertex_main"); break;
            case _TESS_CONTROL_SHADER: snprintf(entry_point, sizeof(entry_point), "mgl_tess_control_main"); break;
            case _TESS_EVALUATION_SHADER: snprintf(entry_point, sizeof(entry_point), "mgl_tess_evaluation_main"); break;
            case _GEOMETRY_SHADER: snprintf(entry_point, sizeof(entry_point), "mgl_geometry_main"); break;
            case _FRAGMENT_SHADER: snprintf(entry_point, sizeof(entry_point), "mgl_fragment_main"); break;
            case _COMPUTE_SHADER: snprintf(entry_point, sizeof(entry_point), "mgl_compute_main"); break;
            case _TASK_SHADER: snprintf(entry_point, sizeof(entry_point), "mgl_task_main"); break;
            case _MESH_SHADER: snprintf(entry_point, sizeof(entry_point), "mgl_mesh_main"); break;
            default: // CRITICAL FIX: Handle error gracefully instead of crashing
            MGL_ERR("MGL ERROR: Critical error in program.c at line %d\n", __LINE__);
            STATE(error) = GL_INVALID_OPERATION;
        }
    }

    const char *cleansed_entry_point;
    cleansed_entry_point = spvc_compiler_get_cleansed_entry_point_name(compiler_msl, "main", model);

    spvc_result err;
    err = spvc_compiler_rename_entry_point(compiler_msl, cleansed_entry_point, entry_point, model);

    if (err != SPVC_SUCCESS)
    {
        MGL_ERR("MGL Error: could not rename the entry point for stage %d: %s\n", stage,
                spvc_context_get_last_error_string(context));
        spvc_context_destroy(context);

        ERROR_RETURN_VALUE(GL_INVALID_OPERATION, NULL);
    }

    // set the entry point for metal
    if (entry_override == NULL)
    {
        free((void *)ptr->shader_slots[stage]->entry_point);
        ptr->shader_slots[stage]->entry_point = strdup(entry_point);
    }

    free(sp->entry_point);
    sp->entry_point = strdup(entry_point);

    // compute shader
    if (stage == _COMPUTE_SHADER)
    {
        spvc_result res;
        const spvc_entry_point *entry_points;
        size_t num_entry_points;

        res = spvc_compiler_get_entry_points(compiler_msl, &entry_points, &num_entry_points);

        if (res != SPVC_SUCCESS)
        {
            MGL_ERR("MGL Error: could not read compute entry points: %s\n",
                    spvc_context_get_last_error_string(context));
            spvc_context_destroy(context);

            ERROR_RETURN_VALUE(GL_INVALID_OPERATION, NULL);
        }
        
        for(int i=0; i<num_entry_points; i++)
        {
            DEBUG_PRINT("Entry point: %s Execution Model: %d\n", entry_points[i].name, entry_points[i].execution_model);
        }

        ptr->local_workgroup_size.x = spvc_compiler_get_execution_mode_argument_by_index(compiler_msl, SpvExecutionModeLocalSize, 0);
        ptr->local_workgroup_size.y = spvc_compiler_get_execution_mode_argument_by_index(compiler_msl, SpvExecutionModeLocalSize, 1);
        ptr->local_workgroup_size.z = spvc_compiler_get_execution_mode_argument_by_index(compiler_msl, SpvExecutionModeLocalSize, 2);
    }
    
    // Do some basic reflection.
    spvc_compiler_create_shader_resources(compiler_msl, &resources);
    // The exact types MGL consumes, listed rather than ranged: the enum's
    // numbering has changed upstream and a range silently misses the new ones.
    static const spvc_resource_type reflected_types[] = {
        SPVC_RESOURCE_TYPE_UNIFORM_BUFFER,
        SPVC_RESOURCE_TYPE_UNIFORM_CONSTANT,
        SPVC_RESOURCE_TYPE_STORAGE_BUFFER,
        SPVC_RESOURCE_TYPE_STAGE_INPUT,
        SPVC_RESOURCE_TYPE_STAGE_OUTPUT,
        SPVC_RESOURCE_TYPE_SUBPASS_INPUT,
        SPVC_RESOURCE_TYPE_STORAGE_IMAGE,
        SPVC_RESOURCE_TYPE_SAMPLED_IMAGE,
        SPVC_RESOURCE_TYPE_ATOMIC_COUNTER,
        SPVC_RESOURCE_TYPE_PUSH_CONSTANT,
        SPVC_RESOURCE_TYPE_SEPARATE_IMAGE,
        SPVC_RESOURCE_TYPE_SEPARATE_SAMPLERS,
    };

    for (size_t rt_index = 0; rt_index < sizeof(reflected_types) / sizeof(reflected_types[0]); rt_index++)
    {
        int res_type = (int)reflected_types[rt_index];
#if DEBUG
        const char *res_name[] = {"NONE", "UNIFORM_BUFFER", "UNIFORM_CONSTANT", "STORAGE_BUFFER", "STAGE_INPUT", "STAGE_OUTPUT",
            "SUBPASS_INPUT", "STORAGE_INPUT", "SAMPLED_IMAGE", "ATOMIC_COUNTER", "PUSH_CONSTANT", "SEPARATE_IMAGE",
            "SEPARATE_SAMPLERS", "ACCELERATION_STRUCTURE", "RAY_QUERY"};
#endif
        
        spvc_resources_get_resource_list_for_type(resources, res_type, &list, &count);

        freeResourceList(&ptr->spirv_resources_list[stage][res_type]);
        ptr->spirv_resources_list[stage][res_type].count = (GLuint)count;

        // CRITICAL SECURITY FIX: Prevent integer overflow in resource allocation
        // Check if count * sizeof(SpirvResource) would overflow size_t
        if (count > SIZE_MAX / sizeof(SpirvResource)) {
            MGL_ERR("MGL SECURITY ERROR: Resource count %zu would cause allocation overflow\n", count);
            { spvc_context_destroy(context); ERROR_RETURN_VALUE(GL_OUT_OF_MEMORY, NULL); }
        }

        size_t alloc_size = count * sizeof(SpirvResource);
        // zeroed, not raw: msl_index is filled in only after the MSL is emitted,
        // and anything read before that must be a slot number, not heap garbage
        ptr->spirv_resources_list[stage][res_type].list = (SpirvResource *)calloc(count ? count : 1, sizeof(SpirvResource));
        if (!ptr->spirv_resources_list[stage][res_type].list) {
            MGL_ERR("MGL SECURITY ERROR: Failed to allocate %zu bytes for resource list\n", alloc_size);
            { spvc_context_destroy(context); ERROR_RETURN_VALUE(GL_OUT_OF_MEMORY, NULL); }
        }

        for (i = 0; i < count; i++)
        {
            DEBUG_PRINT("res_type: %d ID: %u, BaseTypeID: %u, TypeID: %u, Name: %s ", res_type, list[i].id, list[i].base_type_id, list[i].type_id,
                   list[i].name);
            
            switch(res_type)
            {
                case SPVC_RESOURCE_TYPE_UNIFORM_BUFFER:
                case SPVC_RESOURCE_TYPE_UNIFORM_CONSTANT:
                case SPVC_RESOURCE_TYPE_STORAGE_BUFFER:
                case SPVC_RESOURCE_TYPE_ATOMIC_COUNTER:
                    DEBUG_PRINT("Set: %u, Binding: %u Uniform: %d offset: %d\n",
                           spvc_compiler_get_decoration(compiler_msl, list[i].id, SpvDecorationDescriptorSet),
                           spvc_compiler_get_decoration(compiler_msl, list[i].id, SpvDecorationBinding),
                           spvc_compiler_get_decoration(compiler_msl, list[i].id, SpvDecorationUniform),
                           spvc_compiler_get_decoration(compiler_msl, list[i].id, SpvDecorationOffset));
                    break;

                case SPVC_RESOURCE_TYPE_STAGE_INPUT:
                case SPVC_RESOURCE_TYPE_STAGE_OUTPUT:
                case SPVC_RESOURCE_TYPE_SUBPASS_INPUT:
                    DEBUG_PRINT("Set: %u, Location: %d Index: %d, offset: %d\n",
                           spvc_compiler_get_decoration(compiler_msl, list[i].id, SpvDecorationDescriptorSet),
                           spvc_compiler_get_decoration(compiler_msl, list[i].id, SpvDecorationLocation),
                           spvc_compiler_get_decoration(compiler_msl, list[i].id, SpvDecorationIndex),
                           spvc_compiler_get_decoration(compiler_msl, list[i].id, SpvDecorationOffset));
                    break;
                    
                case SPVC_RESOURCE_TYPE_SAMPLED_IMAGE:
                case SPVC_RESOURCE_TYPE_SEPARATE_IMAGE:
                    DEBUG_PRINT("Set: %u, Location: %d\n",
                           spvc_compiler_get_decoration(compiler_msl, list[i].id, SpvDecorationDescriptorSet),
                           spvc_compiler_get_decoration(compiler_msl, list[i].id, SpvDecorationLocation));
                    break;

                default:
                    DEBUG_PRINT("Set: %u, Binding: %u Location: %d Index: %d, Uniform: %d offset: %d\n",
                           spvc_compiler_get_decoration(compiler_msl, list[i].id, SpvDecorationDescriptorSet),
                           spvc_compiler_get_decoration(compiler_msl, list[i].id, SpvDecorationBinding),
                           spvc_compiler_get_decoration(compiler_msl, list[i].id, SpvDecorationLocation),
                           spvc_compiler_get_decoration(compiler_msl, list[i].id, SpvDecorationIndex),
                           spvc_compiler_get_decoration(compiler_msl, list[i].id, SpvDecorationUniform),
                           spvc_compiler_get_decoration(compiler_msl, list[i].id, SpvDecorationOffset));
                    break;
            }
            
            ptr->spirv_resources_list[stage][res_type].list[i]._id = list[i].id;
            ptr->spirv_resources_list[stage][res_type].list[i].base_type_id = list[i].base_type_id;
            ptr->spirv_resources_list[stage][res_type].list[i].type_id = list[i].type_id;
            ptr->spirv_resources_list[stage][res_type].list[i].name = strdup(list[i].name);

            // a sampler moved out of a struct uniform answers to its GL name
            {
                char gl_name[256];

                if (mglOpaqueStructGLName(list[i].name, gl_name, sizeof gl_name))
                {
                    free((void *)ptr->spirv_resources_list[stage][res_type].list[i].name);
                    ptr->spirv_resources_list[stage][res_type].list[i].name = strdup(gl_name);
                }
            }
            ptr->spirv_resources_list[stage][res_type].list[i].set = spvc_compiler_get_decoration(compiler_msl, list[i].id, SpvDecorationDescriptorSet);
            ptr->spirv_resources_list[stage][res_type].list[i].binding = spvc_compiler_get_decoration(compiler_msl, list[i].id, SpvDecorationBinding);
            if (res_type == SPVC_RESOURCE_TYPE_UNIFORM_CONSTANT ||
                res_type == SPVC_RESOURCE_TYPE_SAMPLED_IMAGE ||
                res_type == SPVC_RESOURCE_TYPE_SEPARATE_IMAGE ||
                res_type == SPVC_RESOURCE_TYPE_STORAGE_IMAGE ||
                res_type == SPVC_RESOURCE_TYPE_SEPARATE_SAMPLERS)
            {
                Shader *sh = ptr->shader_slots[stage];
                GLint explicit_loc = (sh && sh->src)
                                   ? explicitUniformLocation(sh->src, list[i].name) : -1;

                ptr->spirv_resources_list[stage][res_type].list[i].location =
                    (explicit_loc >= 0) ? (GLuint)explicit_loc : MGL_NO_LOCATION;
                ptr->spirv_resources_list[stage][res_type].list[i].explicit_location = explicit_loc >= 0;
            }
            else
            {
                GLuint loc = spvc_compiler_get_decoration(compiler_msl, list[i].id, SpvDecorationLocation);

                // an aliased input answers to the attribute it was bound to
                if (stage == _VERTEX_SHADER && res_type == SPVC_RESOURCE_TYPE_STAGE_INPUT && loc < 31 &&
                    ptr->attrib_alias[loc])
                    loc = ptr->attrib_alias[loc] - 1u;

                ptr->spirv_resources_list[stage][res_type].list[i].location = loc;
            }
            // GL reads the texture unit out of the sampler uniform's value. It
            // starts at the binding the shader declared, or at 0 -- not at
            // whatever binding glslang handed out -- and glUniform1i replaces it.
            {
                // The binding belongs to the one program uniform, so a stage
                // that left it off still starts at the unit another stage set.
                GLint declared = -1;

                for (int s = 0; s < _MAX_SHADER_TYPES && declared < 0; s++)
                {
                    Shader *sh = ptr->shader_slots[s];

                    // the preprocessed text, so a binding given through a
                    // #define reads as the number it expands to
                    const char *text = mglShaderPreprocessed(sh);

                    if (text == NULL && sh)
                        text = sh->src;

                    if (text)
                        declared = explicitUniformLayout(text, list[i].name, "binding");
                }

                ptr->spirv_resources_list[stage][res_type].list[i].tex_unit = declared >= 0 ? declared : 0;
                ptr->spirv_resources_list[stage][res_type].list[i].has_binding = declared >= 0;
            }

            // The CTS sizes its buffer from GL_UNIFORM_BLOCK_DATA_SIZE, so a
            // block that reports 0 gets no data written into it at all.
            if (res_type == SPVC_RESOURCE_TYPE_UNIFORM_BUFFER ||
                res_type == SPVC_RESOURCE_TYPE_STORAGE_BUFFER)
            {
                // "uniform Block { ... } b[3];" is three blocks to GL, named
                // Block[0] through Block[2].
                spvc_type var_type = spvc_compiler_get_type_handle(compiler_msl, list[i].type_id);

                ptr->spirv_resources_list[stage][res_type].list[i].array_size = 1;

                if (var_type && spvc_type_get_num_array_dimensions(var_type) == 1)
                {
                    unsigned n = (unsigned)spvc_type_get_array_dimension(var_type, 0);

                    if (n > 1)
                        ptr->spirv_resources_list[stage][res_type].list[i].array_size = (GLint)n;
                }

                spvc_type block_type = spvc_compiler_get_type_handle(compiler_msl, list[i].base_type_id);
                size_t block_size = 0;

                if (block_type &&
                    spvc_compiler_get_declared_struct_size(compiler_msl, block_type, &block_size) == SPVC_SUCCESS)
                {
                    ptr->spirv_resources_list[stage][res_type].list[i].fixed_size = (GLint)block_size;
                    // std140 rounds the block out to a multiple of 16
                    block_size = (block_size + 15) & ~(size_t)15;
                    ptr->spirv_resources_list[stage][res_type].list[i].block_size = (GLint)block_size;
                    ptr->spirv_resources_list[stage][res_type].list[i].member_count =
                        (GLint)spvc_type_get_num_member_types(block_type);
                }

                // readonly, or every member NonWritable: nothing to copy back
                // from a stand-in (MGLRenderer.m shortBlock)
                if (res_type == SPVC_RESOURCE_TYPE_STORAGE_BUFFER)
                {
                    const SpvDecoration *decs = NULL;
                    size_t ndecs = 0;

                    if (spvc_compiler_get_buffer_block_decorations(compiler_msl, list[i].id, &decs, &ndecs) ==
                        SPVC_SUCCESS)
                        for (size_t d = 0; d < ndecs; d++)
                            if (decs[d] == SpvDecorationNonWritable)
                                ptr->spirv_resources_list[stage][res_type].list[i].read_only = GL_TRUE;
                }
            }
            if (getenv("MGL_DEBUG_RESOURCES"))
                MGL_INFO("MGLRES stage=%d type=%d name=%s id=%u basetype=%u set=%u binding=%u location=%u\n",
                        stage, res_type, list[i].name, list[i].id, list[i].base_type_id,
                        ptr->spirv_resources_list[stage][res_type].list[i].set,
                        ptr->spirv_resources_list[stage][res_type].list[i].binding,
                        ptr->spirv_resources_list[stage][res_type].list[i].location);
        }
    }

    // glslang numbers only the blocks it thinks are used, and one read only
    // from a global's initializer keeps binding 0, where SPIRV-Cross takes it
    // for an alias of another block. The GL bindings were recorded above.
    {
        SpirvResourceList *ub = &ptr->spirv_resources_list[stage][SPVC_RESOURCE_TYPE_UNIFORM_BUFFER];

        for (GLuint i = 0; i < ub->count; i++)
            for (GLuint j = 0; j < i; j++)
                if (ub->list[j].set == ub->list[i].set &&
                    spvc_compiler_get_decoration(compiler_msl, ub->list[j]._id, SpvDecorationBinding) ==
                    spvc_compiler_get_decoration(compiler_msl, ub->list[i]._id, SpvDecorationBinding))
                {
                    spvc_compiler_set_decoration(compiler_msl, ub->list[i]._id, SpvDecorationBinding, 1000 + i);
                    break;
                }
    }

    // A failure here means SPIRV-Cross could not turn the SPIR-V into MSL.
    // Returning NULL fails the link, which is the honest answer -- ignoring it
    // hands Metal broken source and the program silently draws nothing.
    if (spvc_compiler_compile(compiler_msl, &result) != SPVC_SUCCESS)
    {
        const char *why = spvc_context_get_last_error_string(context);

        if (!why) why = "SPIRV-Cross could not generate MSL";

        MGL_ERR("MGL Error: MSL generation failed for stage %d: %s\n", stage, why);

        if (ptr->log) free(ptr->log);
        ptr->log = strdup(why);

        spvc_context_destroy(context);

        ERROR_RETURN_VALUE(GL_INVALID_OPERATION, NULL);
    }

    DEBUG_PRINT("\n%s\n", result);

    if (sp)
    {
        sp->raster_off = spvc_compiler_msl_is_rasterization_disabled(compiler_msl) ? GL_TRUE : GL_FALSE;
        sp->needs_sizes = spvc_compiler_msl_needs_buffer_size_buffer(compiler_msl) ? GL_TRUE : GL_FALSE;
    }

    // The counter blocks made before parsing reflect as storage buffers. GL
    // knows them as atomic counter buffers, bound through
    // GL_ATOMIC_COUNTER_BUFFER at the binding the counters declared.
    if (atomic_blocks > 0)
    {
        SpirvResourceList *ssbo = &ptr->spirv_resources_list[stage][SPVC_RESOURCE_TYPE_STORAGE_BUFFER];
        SpirvResourceList *ac = &ptr->spirv_resources_list[stage][SPVC_RESOURCE_TYPE_ATOMIC_COUNTER];
        SpirvResource *grown = (SpirvResource *)realloc(ac->list,
                                    (ac->count + atomic_blocks) * sizeof(SpirvResource));

        if (grown)
        {
            GLuint kept = 0;

            ac->list = grown;

            for (GLuint k = 0; k < ssbo->count; k++)
            {
                int hit = -1;

                for (int a = 0; a < atomic_blocks; a++)
                    if (ssbo->list[k]._id == atomic_ids[a])
                        hit = a;

                if (hit < 0)
                {
                    ssbo->list[kept++] = ssbo->list[k];
                    continue;
                }

                ac->list[ac->count] = ssbo->list[k];
                ac->list[ac->count].binding = atomic_bindings[hit];
                ac->count++;
            }

            ssbo->count = kept;
        }
    }

    // the bindless tables are bound by the draw path, not through GL units
    for (int res_type = 0; res_type < MAX_SPVC_RESOURCE_TYPES; res_type++)
    {
        SpirvResourceList *rlist = &ptr->spirv_resources_list[stage][res_type];
        GLuint kept = 0;

        for (GLuint i = 0; i < rlist->count; i++)
        {
            if (rlist->list[i].name && strncmp(rlist->list[i].name, "mglBindless", 11) == 0)
            {
                free((void *)rlist->list[i].name);
                continue;
            }

            rlist->list[kept++] = rlist->list[i];
        }

        rlist->count = kept;
    }

    // a folded input is still a GL attribute, at the same place as the one it reads
    if (merged_count > 0)
    {
        SpirvResourceList *in = &ptr->spirv_resources_list[stage][SPVC_RESOURCE_TYPE_STAGE_INPUT];
        SpirvResource *grown = (SpirvResource *)realloc(in->list, (in->count + merged_count) * sizeof(SpirvResource));

        if (grown)
        {
            in->list = grown;

            for (int m = 0; m < merged_count; m++)
                for (GLuint k = 0, n0 = in->count; k < n0; k++)
                    if (in->list[k].name && !strcmp(in->list[k].name, merged_kept[m]))
                    {
                        in->list[in->count] = in->list[k];
                        in->list[in->count].name = strdup(merged_removed[m]);
                        in->list[in->count].element_binding = NULL;
                        in->list[in->count].element_unit = NULL;
                        in->count++;
                        break;
                    }
        }
    }

    for (int m = 0; m < merged_count; m++)
    {
        free(merged_removed[m]);
        free(merged_kept[m]);
    }
    merged_count = 0;

    // MSL slots are not a dense run -- an arrayed uniform reserves one index
    // per element -- so ask for each slot rather than counting. They are only
    // assigned once the shader has actually been emitted, hence after compile.
    // Walk the whole array, not MGL's own shorter enum: SPIRV-Cross numbers
    // plain GL uniforms 15, so a _MAX_SPIRV_RES bound skips them and leaves
    // their msl_index holding whatever the allocator handed back.
    for (int res_type = 0; res_type < MAX_SPVC_RESOURCE_TYPES; res_type++)
    {
        SpirvResourceList *rlist = &ptr->spirv_resources_list[stage][res_type];

        for (unsigned i = 0; i < rlist->count; i++)
        {
            unsigned idx = spvc_compiler_msl_get_automatic_resource_binding(compiler_msl, rlist->list[i]._id);

            // A plain uniform the emitted MSL never reads gets no slot. Falling
            // back to its SPIR-V binding handed every one of them slot 0, so
            // setting an unused uniform overwrote whichever one lives there.
            // The same goes for a texture or image, which would otherwise land
            // on a slot a used one owns.
            if (idx == (unsigned)-1 && (res_type == SPVC_RESOURCE_TYPE_UNIFORM_CONSTANT ||
                                        res_type == SPVC_RESOURCE_TYPE_SAMPLED_IMAGE ||
                                        res_type == SPVC_RESOURCE_TYPE_STORAGE_IMAGE))
                rlist->list[i].msl_index = (GLuint)-1;
            else
                rlist->list[i].msl_index = (idx == (unsigned)-1) ? rlist->list[i].binding : idx;

            rlist->list[i].msl_guess = idx == (unsigned)-1;

            // a combined sampler's texture and sampler are numbered apart
            {
                unsigned sidx = spvc_compiler_msl_get_automatic_resource_binding_secondary(compiler_msl,
                                                                                         rlist->list[i]._id);

                rlist->list[i].msl_sampler_index = (sidx == (unsigned)-1) ? rlist->list[i].msl_index : sidx;
            }

            if (res_type == SPVC_RESOURCE_TYPE_SAMPLED_IMAGE && ptr->tex_table[stage])
            {
                unsigned b = spvc_compiler_get_decoration(compiler_msl, rlist->list[i]._id, SpvDecorationBinding);

                if (b < MGL_TEX_PARAM_SLOTS)
                {
                    rlist->list[i].msl_index = table_tex_id[b];
                    rlist->list[i].msl_sampler_index = table_smp_id[b];
                }
            }

            rlist->list[i].gl_type = glTypeFromSpirv(compiler_msl, rlist->list[i].type_id,
                                                     &rlist->list[i].array_size);

            if (res_type == SPVC_RESOURCE_TYPE_STAGE_INPUT || res_type == SPVC_RESOURCE_TYPE_STAGE_OUTPUT)
                rlist->list[i].flat = spvc_compiler_has_decoration(compiler_msl, rlist->list[i]._id, SpvDecorationFlat);
#ifdef MGL_OGL_ES
            if (ctx->es && ptr->shader_slots[stage] && ptr->shader_slots[stage]->src &&
                (res_type == SPVC_RESOURCE_TYPE_STAGE_INPUT || res_type == SPVC_RESOURCE_TYPE_STAGE_OUTPUT))
                rlist->list[i].precision = mglESVaryingPrecision(ptr->shader_slots[stage]->src, rlist->list[i].name,
                                                                 stage == _FRAGMENT_SHADER);
#endif

            // a plain array of arrays takes a location for every element,
            // numbered with the last subscript changing fastest -- and so does
            // one of samplers or images, which Metal is handed flat in the
            // same order
            rlist->list[i].dim_count = 0;

            if (res_type == SPVC_RESOURCE_TYPE_UNIFORM_CONSTANT || res_type == SPVC_RESOURCE_TYPE_SAMPLED_IMAGE ||
                res_type == SPVC_RESOURCE_TYPE_SEPARATE_IMAGE || res_type == SPVC_RESOURCE_TYPE_STORAGE_IMAGE)
            {
                spvc_type at = spvc_compiler_get_type_handle(compiler_msl, rlist->list[i].type_id);
                unsigned nd = at ? spvc_type_get_num_array_dimensions(at) : 0;

                rlist->list[i].is_array = nd > 0;

                if (nd > 1 && nd <= 4)
                {
                    GLint total = 1;

                    // SPIRV-Cross keeps the innermost size first
                    for (unsigned d = 0; d < nd; d++)
                    {
                        unsigned n = spvc_type_get_array_dimension(at, d);

                        rlist->list[i].dims[nd - 1 - d] = n ? (GLint)n : 1;
                        total *= n ? (GLint)n : 1;
                    }

                    rlist->list[i].dim_count = (GLint)nd;
                    rlist->list[i].array_size = total;
                }

                // a sampler kept flat for want of arrays of arrays
                if (nd == 1 && rlist->list[i].name)
                {
                    int d[4];
                    int dn = mglOpaqueStructTakeSizes((char *)rlist->list[i].name, d, 4);

                    for (int k = 0; k < dn; k++)
                        rlist->list[i].dims[k] = d[k];

                    if (dn > 1)
                        rlist->list[i].dim_count = dn;
                }
            }

            // layout(binding = N) on an array gives its elements N, N+1, ...; with none they all start at 0
            if ((res_type == SPVC_RESOURCE_TYPE_SAMPLED_IMAGE ||
                 res_type == SPVC_RESOURCE_TYPE_STORAGE_IMAGE) && rlist->list[i].array_size > 1)
            {
                free(rlist->list[i].element_unit);
                rlist->list[i].element_unit = (GLint *)calloc((size_t)rlist->list[i].array_size, sizeof(GLint));

                if (rlist->list[i].element_unit)
                    for (GLint e = 0; e < rlist->list[i].array_size; e++)
                        rlist->list[i].element_unit[e] = rlist->list[i].tex_unit +
                                                         (rlist->list[i].has_binding ? e : 0);
            }

            if (res_type == SPVC_RESOURCE_TYPE_STORAGE_IMAGE)
            {
                spvc_bool was_arrayed = SPVC_FALSE;

                rlist->list[i].cube_as_array =
                    spvc_compiler_msl_is_cube_image_emulated_as_array(compiler_msl, rlist->list[i].type_id,
                                                                      &was_arrayed) ? GL_TRUE : GL_FALSE;

                if (rlist->list[i].cube_as_array)
                    rlist->list[i].gl_type = cubeTypeFor2DArray(rlist->list[i].gl_type, was_arrayed);

                rlist->list[i].atomic =
                    spvc_compiler_msl_is_image_used_atomically(compiler_msl, rlist->list[i]._id) ? GL_TRUE : GL_FALSE;
            }
            rlist->list[i].block_index = -1;
            rlist->list[i].offset = -1;

            // A block declared as an instance array is one SPIR-V resource but
            // several GL blocks. Each gets its own binding, and SPIRV-Cross
            // gives each its own Metal buffer slot running on from the first.
            if (res_type == SPVC_RESOURCE_TYPE_UNIFORM_BUFFER ||
                res_type == SPVC_RESOURCE_TYPE_STORAGE_BUFFER)
            {
                spvc_type rt = spvc_compiler_get_type_handle(compiler_msl, rlist->list[i].type_id);

                // even a one element array is an array to GL: the block is
                // named "Block[0]", not "Block"
                if (rt && spvc_type_get_num_array_dimensions(rt) > 0)
                {
                    GLint n = rlist->list[i].array_size > 0 ? rlist->list[i].array_size : 1;

                    free(rlist->list[i].element_binding);
                    rlist->list[i].element_binding = (GLuint *)calloc((size_t)n, sizeof(GLuint));

                    if (rlist->list[i].element_binding)
                        for (GLint e = 0; e < n; e++)
                            rlist->list[i].element_binding[e] = rlist->list[i].binding + (GLuint)e;
                }
            }
        }
    }

    // a plain uniform of struct type is one buffer but many GL uniforms
    addStructUniformLeaves(compiler_msl, ptr, stage);

    // GL treats the members of a uniform block as active uniforms of their own,
    // with offsets and strides the app needs to lay its buffer out. Collect them.
    {
        SpirvResourceList *blocks = &ptr->spirv_resources_list[stage][SPVC_RESOURCE_TYPE_UNIFORM_BUFFER];
        GLuint total = 0;
        GLuint block_base = 0;

        // uniformBlockAt numbers unique block names across every stage, so
        // members have to point at the same global index the block queries use
        for (int prev = _VERTEX_SHADER; prev < stage; prev++)
        {
            SpirvResourceList *pl = &ptr->spirv_resources_list[prev][SPVC_RESOURCE_TYPE_UNIFORM_BUFFER];

            // an instance array is several GL blocks, so it takes that many
            // indices -- members used to point at the wrong block entirely
            for (GLuint pb = 0; pb < pl->count; pb++)
                if (!programBlockSeenEarlier(ptr, prev, pb))
                    block_base += (pl->list[pb].array_size > 1) ? (GLuint)pl->list[pb].array_size : 1;
        }

        for (GLuint b = 0; b < blocks->count; b++)
        {
            spvc_type bt = spvc_compiler_get_type_handle(compiler_msl, blocks->list[b].base_type_id);

            // a struct member flattens into its leaves, so count those
            total += bt ? countBlockLeaves(compiler_msl, bt, 0)
                        : (GLuint)(blocks->list[b].member_count > 0 ? blocks->list[b].member_count : 0);
        }

        freeResourceList(&ptr->block_uniforms[stage]);
        ptr->block_uniforms[stage].list = (SpirvResource *)calloc(total ? total : 1, sizeof(SpirvResource));

        if (ptr->block_uniforms[stage].list)
        {
            GLuint out = 0;

            GLuint local = 0;

            for (GLuint b = 0; b < blocks->count; b++)
            {
                spvc_type bt = spvc_compiler_get_type_handle(compiler_msl, blocks->list[b].base_type_id);

                if (!bt)
                    continue;

                // a block already seen in an earlier stage keeps that index
                if (programBlockSeenEarlier(ptr, stage, b))
                    continue;

                {
                    const char *block_name = spvc_compiler_get_name(compiler_msl, (SpvId)blocks->list[b].base_type_id);
                    const char *inst_name = spvc_compiler_get_name(compiler_msl, (SpvId)blocks->list[b]._id);
                    bool has_instance = inst_name && inst_name[0] &&
                                        !(block_name && !strcmp(inst_name, block_name));
                    const char *prefix = (has_instance && block_name && block_name[0]) ? block_name : NULL;

                    flattenBlockMembers(compiler_msl, ptr, stage, bt,
                                        (spvc_type_id)blocks->list[b].base_type_id,
                                        prefix, 0, (GLint)(block_base + local), 0,
                                        &out, total);
                }

                local += (blocks->list[b].array_size > 1) ? (GLuint)blocks->list[b].array_size : 1;
            }

            ptr->block_uniforms[stage].count = out;
        }
    }

    if (getenv("MGL_DEBUG_RESOURCES"))
        for (int res_type = 0; res_type < MAX_SPVC_RESOURCE_TYPES; res_type++)
        {
            SpirvResourceList *rlist = &ptr->spirv_resources_list[stage][res_type];

            for (unsigned i = 0; i < rlist->count; i++)
                MGL_INFO("MGLMSL stage=%d type=%d name=%s msl_index=%u\n",
                         stage, res_type, rlist->list[i].name, rlist->list[i].msl_index);
        }

    if (getenv("MGL_DEBUG_MSL"))
        MGL_INFO("---- MSL stage %d ----\n%s\n", stage, result);

    // a fragment function that ends in discard has no return, an error since macOS 27
    static const char pragma[] = "#pragma clang diagnostic ignored \"-Wmtl-shader-return-type\"\n";

    str_ret = mglFenceMsl(pragma, result);

    // and the texture-parameter wrapper
    if (str_ret)
    {
        char *fenced = mglFenceTexWrap(str_ret);

        free(str_ret);
        str_ret = fenced;
    }

    // the sample mask and alpha test only in the variant a draw asks for
    if (str_ret && stage == _FRAGMENT_SHADER &&
        spvc_compiler_get_execution_model(compiler_msl) == SpvExecutionModelFragment)
        str_ret = coverageGuards(str_ret);

    // Frees all memory we allocated so far.
    spvc_context_destroy(context);

    return str_ret;
}


static void assignPipeLocations(Program *ptr, spvc_compiler compiler, int stage)
{
    Shader *sh = ptr->shader_slots[stage];
    bool inputs = stage == _VERTEX_SHADER;
    spvc_resources res = NULL;
    const spvc_reflected_resource *list = NULL;
    size_t count = 0;
    bool used[256] = { false };
    GLubyte comps_used[256] = { 0 };

    if (sh == NULL || sh->src == NULL)
        return;

    if (spvc_compiler_create_shader_resources(compiler, &res) != SPVC_SUCCESS ||
        spvc_resources_get_resource_list_for_type(res, inputs ? SPVC_RESOURCE_TYPE_STAGE_INPUT
                                                              : SPVC_RESOURCE_TYPE_STAGE_OUTPUT,
                                                  &list, &count) != SPVC_SUCCESS)
        return;

    GLint want[64];
    GLuint slots[64];

    if (count > 64)
        count = 64;

    if (inputs)
        memset(ptr->attrib_alias, 0, sizeof ptr->attrib_alias);

    for (size_t i = 0; i < count; i++)
    {
        spvc_type t = spvc_compiler_get_type_handle(compiler, list[i].type_id);
        GLuint n = 1;

        if (t && spvc_type_get_num_array_dimensions(t) > 0 && spvc_type_array_dimension_is_literal(t, 0))
            n = spvc_type_get_array_dimension(t, 0);

        // a matrix input takes one location per column
        if (inputs && t && spvc_type_get_columns(t) > 1)
            n *= spvc_type_get_columns(t);

        slots[i] = n ? n : 1;
        want[i] = explicitLayout(sh->src, list[i].name, "location", inputs ? "in" : "out");

        // glslang worked the expression out into the SPIR-V
        if (want[i] == -2)
            want[i] = (GLint)spvc_compiler_get_decoration(compiler, list[i].id, SpvDecorationLocation);

        if (want[i] < 0)
        {
            __typeof__(ptr->attrib_binds[0]) *binds = inputs ? ptr->attrib_binds : ptr->frag_binds;
            GLint nb = inputs ? ptr->attrib_bind_count : ptr->frag_bind_count;

            for (GLint b = 0; b < nb; b++)
                if (!strcmp(binds[b].name, list[i].name))
                    want[i] = (GLint)binds[b].location;
        }

        // a component= input only takes part of its location
        GLuint comp = spvc_compiler_get_decoration(compiler, list[i].id, SpvDecorationComponent);
        GLuint width = t ? spvc_type_get_vector_size(t) * (spvc_type_get_bit_width(t) == 64 ? 2 : 1) : 4;
        GLubyte mask = (width >= 4 || comp + width > 4) ? (GLubyte)(0xf << comp) & 0xf
                                                        : (GLubyte)(((1u << width) - 1) << comp);

        // a second input bound to a taken attribute moves to a spare one
        if (inputs && want[i] >= 0 && want[i] + slots[i] <= 16)
        {
            bool taken = false;

            for (GLuint k = 0; k < slots[i]; k++)
                taken |= (comps_used[want[i] + k] & mask) != 0;

            for (GLint spare = 16; taken && spare + (GLint)slots[i] <= 31; spare++)
            {
                bool free_run = true;

                for (GLuint k = 0; k < slots[i]; k++)
                    free_run &= !used[spare + k] && ptr->attrib_alias[spare + k] == 0;

                if (!free_run)
                    continue;

                for (GLuint k = 0; k < slots[i]; k++)
                    ptr->attrib_alias[spare + k] = (GLubyte)(want[i] + k + 1);

                want[i] = spare;
                break;
            }
        }

        if (want[i] >= 0)
            for (GLuint k = 0; k < slots[i] && want[i] + k < 256; k++)
            {
                used[want[i] + k] = true;
                comps_used[want[i] + k] |= mask;
            }
    }

    for (size_t i = 0; i < count; i++)
    {
        GLint at = want[i];

        if (at < 0)
        {
            for (at = 0; at + (GLint)slots[i] <= 256; at++)
            {
                bool free_run = true;

                for (GLuint k = 0; k < slots[i]; k++)
                    if (used[at + k])
                        free_run = false;

                if (free_run)
                    break;
            }

            for (GLuint k = 0; k < slots[i] && at + k < 256; k++)
                used[at + k] = true;
        }

        spvc_compiler_set_decoration(compiler, list[i].id, SpvDecorationLocation, (unsigned)at);
    }
}

// GL locations are per program, not per stage. Give every plain uniform the
// linker left unlocated one of its own, and let the same name in two stages
// share a location the way GL says it must.
// Plain uniforms first, then samplers and images: all of them are GL uniforms
// and share one run of locations.
static const int location_res_types[] = {
    SPVC_RESOURCE_TYPE_UNIFORM_CONSTANT,
    SPVC_RESOURCE_TYPE_SAMPLED_IMAGE,
    SPVC_RESOURCE_TYPE_SEPARATE_IMAGE,
    SPVC_RESOURCE_TYPE_STORAGE_IMAGE,
    SPVC_RESOURCE_TYPE_SEPARATE_SAMPLERS,
};

// GL 4.6 section 7.3: two different uniforms at one location, or a location
// past the limit, fail the link. Returns the reason, or NULL.
static const char *uniformLocationProblem(Program *ptr)
{
    int kinds = (int)(sizeof(location_res_types) / sizeof(location_res_types[0]));

    for (int k = 0; k < kinds; k++)
        for (int stage = _VERTEX_SHADER; stage < _MAX_SHADER_TYPES; stage++)
        {
            SpirvResourceList *list = &ptr->spirv_resources_list[stage][location_res_types[k]];

            for (GLuint i = 0; i < list->count; i++)
            {
                SpirvResource *a = &list->list[i];
                GLuint an = a->array_size > 1 ? (GLuint)a->array_size : 1;

                // implicit ones too: with no room left the linker numbered
                // them off the end
                if (a->name && a->location != MGL_NO_LOCATION && a->location + an > MGL_GL_UNIFORM_LOCATIONS &&
                    !mglIsDriverUniform(a->name) && !strstr(a->name, MGL_SUBROUTINE_SUFFIX))
                    return "link failed: the uniforms need more than GL_MAX_UNIFORM_LOCATIONS locations";

                if (!a->explicit_location || a->name == NULL)
                    continue;

                for (int k2 = 0; k2 < kinds; k2++)
                    for (int st2 = _VERTEX_SHADER; st2 < _MAX_SHADER_TYPES; st2++)
                    {
                        SpirvResourceList *l2 = &ptr->spirv_resources_list[st2][location_res_types[k2]];

                        for (GLuint j = 0; j < l2->count; j++)
                        {
                            SpirvResource *b = &l2->list[j];
                            GLuint bn = b->array_size > 1 ? (GLuint)b->array_size : 1;

                            if (b == a || b->name == NULL || b->location == MGL_NO_LOCATION ||
                                !strcmp(a->name, b->name) || b->gl_type == 0)
                                continue;

                            // a struct's leaves share their owner's buffer, not its location
                            if (b->offset >= 0 || a->offset >= 0)
                                continue;

                            if (a->location < b->location + bn && b->location < a->location + an)
                                return "link failed: two uniforms were given the same location";
                        }
                    }
            }
        }

    return NULL;
}

// Each stage may use only so many image uniforms, an array counting every
// element, and the program as a whole only so many more
static const char *imageUniformProblem(GLMContext ctx, Program *ptr)
{
    GLint limits[_MAX_SHADER_TYPES] = { 0 };
    GLint total = 0;

    limits[_VERTEX_SHADER] = STATE_VAR(max_vertex_image_uniforms);
    limits[_TESS_CONTROL_SHADER] = STATE_VAR(max_tess_control_image_uniforms);
    limits[_TESS_EVALUATION_SHADER] = STATE_VAR(max_tess_evaluation_image_uniforms);
    limits[_GEOMETRY_SHADER] = STATE_VAR(max_geometry_image_uniforms);
    limits[_FRAGMENT_SHADER] = STATE_VAR(max_fragment_image_uniforms);
    limits[_COMPUTE_SHADER] = STATE_VAR(max_compute_image_uniforms);

    for (int stage = _VERTEX_SHADER; stage < _MAX_SHADER_TYPES; stage++)
    {
        SpirvResourceList *list = &ptr->spirv_resources_list[stage][SPVC_RESOURCE_TYPE_STORAGE_IMAGE];
        GLint used = 0;

        // the geometry stage's generated pass-through files under compute
        if (stage == _COMPUTE_SHADER && ptr->shader_slots[_COMPUTE_SHADER] == NULL)
            continue;

        for (GLuint i = 0; i < list->count; i++)
            used += list->list[i].array_size > 1 ? list->list[i].array_size : 1;

        if (used > limits[stage])
            return "link failed: a stage uses more image uniforms than its GL_MAX_*_IMAGE_UNIFORMS";

        if (stage != _COMPUTE_SHADER)
            total += used;
    }

    if (total > STATE_VAR(max_combined_image_uniforms))
        return "link failed: more image uniforms than GL_MAX_COMBINED_IMAGE_UNIFORMS";

    return NULL;
}

// Bytes a SPIR-V type takes, near enough to check a limit: no padding.
static uint64_t spirvTypeBytes(const uint32_t *w, size_t n, uint32_t id, int depth)
{
    for (size_t i = 5; i < n && depth < 16; i += (w[i] >> 16) ? (w[i] >> 16) : 1)
    {
        uint32_t op = w[i] & 0xFFFF, len = w[i] >> 16;

        if (len < 2 || w[i + 1] != id)
            continue;

        switch (op)
        {
            case 20: return 4;                                              // OpTypeBool
            case 21: case 22: return w[i + 2] / 8;                          // OpTypeInt, OpTypeFloat
            case 23: case 24: return w[i + 3] * spirvTypeBytes(w, n, w[i + 2], depth + 1);  // vector, matrix
            case 28:                                                        // OpTypeArray
            {
                uint64_t count = 0;

                for (size_t j = 5; j < n; j += (w[j] >> 16) ? (w[j] >> 16) : 1)
                    if ((w[j] & 0xFFFF) == 43 && w[j + 2] == w[i + 3])      // OpConstant
                        count = w[j + 3];

                return count * spirvTypeBytes(w, n, w[i + 2], depth + 1);
            }
            case 30:                                                        // OpTypeStruct
            {
                uint64_t sum = 0;

                for (uint32_t m = 2; m < len; m++)
                    sum += spirvTypeBytes(w, n, w[i + m], depth + 1);

                return sum;
            }
        }
    }

    return 0;
}

// what a compute shader's shared variables take
static uint64_t sharedMemoryBytes(const Spirv *sp)
{
    const uint32_t *w = sp->ir;
    uint64_t total = 0;

    for (size_t i = 5; w && i < sp->size; i += (w[i] >> 16) ? (w[i] >> 16) : 1)
    {
        // OpVariable in the Workgroup storage class
        if ((w[i] & 0xFFFF) != 59 || (w[i] >> 16) < 4 || w[i + 3] != 4)
            continue;

        // its pointer type names the pointee
        for (size_t j = 5; j < sp->size; j += (w[j] >> 16) ? (w[j] >> 16) : 1)
            if ((w[j] & 0xFFFF) == 32 && w[j + 1] == w[i + 1])
                total += spirvTypeBytes(w, sp->size, w[j + 3], 0);
    }

    return total;
}

static bool mglInternalBlock(const char *name)
{
    return name && (!strncmp(name, "mgl", 3) || !strncmp(name, "Mgl", 3)) && isupper((unsigned char)name[3]);
}

// GL 4.6 7.6.2 and 7.8, 19.1: a program over a stage's block, shared memory or
// work group limits does not link
static const char *limitProblem(GLMContext ctx, Program *ptr)
{
    static const int types[2] = { SPVC_RESOURCE_TYPE_UNIFORM_BUFFER, SPVC_RESOURCE_TYPE_STORAGE_BUFFER };
    GLuint limits[2][_MAX_SHADER_TYPES] = {
        { STATE_VAR(max_vertex_uniform_blocks), STATE_VAR(max_tess_control_uniform_blocks),
          STATE_VAR(max_tess_evaluation_uniform_blocks), STATE_VAR(max_geometry_uniform_blocks),
          STATE_VAR(max_fragment_uniform_blocks), STATE_VAR(max_compute_uniform_blocks) },
        { STATE_VAR(max_vertex_shader_storage_blocks), STATE_VAR(max_tess_control_shader_storage_blocks),
          STATE_VAR(max_tess_evaluation_shader_storage_blocks), STATE_VAR(max_geometry_shader_storage_blocks),
          STATE_VAR(max_fragment_shader_storage_blocks), STATE_VAR(max_compute_shader_storage_blocks) },
    };
    GLuint combined[2] = { STATE_VAR(max_combined_uniform_blocks), STATE_VAR(max_combined_shader_storage_blocks) };

    for (int t = 0; t < 2; t++)
    {
        GLuint total = 0;

        for (int stage = _VERTEX_SHADER; stage <= _COMPUTE_SHADER; stage++)
        {
            SpirvResourceList *list = &ptr->spirv_resources_list[stage][types[t]];
            GLuint used = 0;

            if (ptr->shader_slots[stage] == NULL)
                continue;

            for (GLuint i = 0; i < list->count; i++)
                if (!mglInternalBlock(list->list[i].name))
                    used += list->list[i].array_size > 1 ? (GLuint)list->list[i].array_size : 1;

            if (limits[t][stage] && used > limits[t][stage])
                return t ? "link failed: a stage uses more storage blocks than its GL_MAX_*_SHADER_STORAGE_BLOCKS"
                         : "link failed: a stage uses more uniform blocks than its GL_MAX_*_UNIFORM_BLOCKS";

            total += used;
        }

        if (combined[t] && total > combined[t])
            return t ? "link failed: more storage blocks than GL_MAX_COMBINED_SHADER_STORAGE_BLOCKS"
                     : "link failed: more uniform blocks than GL_MAX_COMBINED_UNIFORM_BLOCKS";
    }

    // every location the vertex inputs take, a matrix one per column
    if (ptr->shader_slots[_VERTEX_SHADER])
    {
        SpirvResourceList *in = &ptr->spirv_resources_list[_VERTEX_SHADER][SPVC_RESOURCE_TYPE_STAGE_INPUT];
        GLuint used = 0;
        uint64_t taken = 0;

        for (GLuint i = 0; i < in->count; i++)
        {
            GLenum t = in->list[i].gl_type;
            GLuint columns = (t == GL_FLOAT_MAT2 || t == GL_FLOAT_MAT2x3 || t == GL_FLOAT_MAT2x4) ? 2 :
                             (t == GL_FLOAT_MAT3 || t == GL_FLOAT_MAT3x2 || t == GL_FLOAT_MAT3x4) ? 3 :
                             (t == GL_FLOAT_MAT4 || t == GL_FLOAT_MAT4x2 || t == GL_FLOAT_MAT4x3) ? 4 : 1;
            GLuint n = columns * (GLuint)(in->list[i].array_size > 1 ? in->list[i].array_size : 1);
            GLuint loc = in->list[i].location;

            if (!in->list[i].name || mglInternalBlock(in->list[i].name))
                continue;

            // inputs bound to the same location (ES 1.00 aliasing) count once
            if (loc != MGL_NO_LOCATION && loc + n <= 64)
            {
                uint64_t bits = (n == 64 ? ~0ull : ((1ull << n) - 1)) << loc;

                used += __builtin_popcountll(bits & ~taken);
                taken |= bits;
            }
            else
                used += n;
        }

        if (used > (GLuint)ctx->state.max_vertex_attribs)
            return "link failed: the vertex inputs need more than GL_MAX_VERTEX_ATTRIBS locations";
    }

    if (ptr->shader_slots[_COMPUTE_SHADER])
    {
        uint64_t invocations = (uint64_t)ptr->local_workgroup_size.x * ptr->local_workgroup_size.y *
                               ptr->local_workgroup_size.z;

        if (invocations > STATE_VAR(max_compute_work_group_invocations))
            return "link failed: the work group is larger than GL_MAX_COMPUTE_WORK_GROUP_INVOCATIONS";

        if (sharedMemoryBytes(&ptr->spirv[_COMPUTE_SHADER]) > STATE_VAR(max_compute_shared_memory_size))
            return "link failed: shared variables take more than GL_MAX_COMPUTE_SHARED_MEMORY_SIZE";
    }

    return NULL;
}

// The first run of n locations nobody has taken, so an explicit location at
// the top of the range does not push every implicit one off the end.
static GLuint freeLocations(const bool *used, GLuint n, GLuint from)
{
    for (GLuint at = from; at + n <= MAX_UNIFORM_LOCATIONS; at++)
    {
        GLuint k = 0;

        while (k < n && !used[at + k])
            k++;

        if (k == n)
            return at;

        at += k;
    }

    return MAX_UNIFORM_LOCATIONS;
}

static void assignUniformLocations(Program *ptr)
{
    bool used[MAX_UNIFORM_LOCATIONS];
    int kinds = (int)(sizeof(location_res_types) / sizeof(location_res_types[0]));

    memset(used, 0, sizeof used);
    mglForgetUniformSlots(ptr);

    for (int k = 0; k < kinds; k++)
        for (int stage = _VERTEX_SHADER; stage < _MAX_SHADER_TYPES; stage++)
        {
            SpirvResourceList *list = &ptr->spirv_resources_list[stage][location_res_types[k]];

            for (GLuint i = 0; i < list->count; i++)
            {
                GLuint n = list->list[i].array_size > 1 ? (GLuint)list->list[i].array_size : 1;

                if (list->list[i].location == MGL_NO_LOCATION)
                    continue;

                for (GLuint l = list->list[i].location; l < list->list[i].location + n && l < MAX_UNIFORM_LOCATIONS; l++)
                    used[l] = true;
            }
        }

    // The members of a struct given layout(location) follow on from it, one
    // location per element, in the order they are declared
    for (int stage = _VERTEX_SHADER; stage < _MAX_SHADER_TYPES; stage++)
    {
        SpirvResourceList *list = &ptr->spirv_resources_list[stage][SPVC_RESOURCE_TYPE_UNIFORM_CONSTANT];

        for (GLuint o = 0; o < list->count; o++)
        {
            SpirvResource *owner = &list->list[o];
            GLuint at;

            if (owner->offset >= 0 || !owner->explicit_location || owner->location == MGL_NO_LOCATION)
                continue;

            at = owner->location;

            for (GLuint i = 0; i < list->count; i++)
            {
                SpirvResource *leaf = &list->list[i];
                GLuint n = leaf->array_size > 1 ? (GLuint)leaf->array_size : 1;

                if (leaf->offset < 0 || leaf->_id != owner->_id || leaf->location != MGL_NO_LOCATION)
                    continue;

                leaf->location = at;
                leaf->explicit_location = GL_TRUE;

                for (GLuint l = at; l < at + n && l < MAX_UNIFORM_LOCATIONS; l++)
                    used[l] = true;

                at += n;
            }
        }
    }

    // a location declared in one stage holds for the same uniform in every stage
    for (int k = 0; k < kinds; k++)
        for (int stage = _VERTEX_SHADER; stage < _MAX_SHADER_TYPES; stage++)
        {
            SpirvResourceList *list = &ptr->spirv_resources_list[stage][location_res_types[k]];

            for (GLuint i = 0; i < list->count; i++)
            {
                if (list->list[i].location != MGL_NO_LOCATION || list->list[i].name == NULL)
                    continue;

                for (int other = _VERTEX_SHADER; other < _MAX_SHADER_TYPES; other++)
                {
                    SpirvResourceList *ol = &ptr->spirv_resources_list[other][location_res_types[k]];

                    for (GLuint j = 0; j < ol->count; j++)
                        if (other != stage && ol->list[j].name && ol->list[j].location != MGL_NO_LOCATION &&
                            ol->list[j].explicit_location && !strcmp(ol->list[j].name, list->list[i].name))
                            list->list[i].location = ol->list[j].location;
                }
            }
        }

    for (int k = 0; k < kinds; k++)
    for (int stage = _VERTEX_SHADER; stage < _MAX_SHADER_TYPES; stage++)
    {
        SpirvResourceList *list = &ptr->spirv_resources_list[stage][location_res_types[k]];

        for (GLuint i = 0; i < list->count; i++)
        {
            bool shared = false;

            // A struct is not a GL uniform -- only its leaves are -- but it
            // still owns the Metal buffer they all live in, and the renderer
            // keys that off a location.
            if (list->list[i].location != MGL_NO_LOCATION)
                continue;

            // the same name in an earlier stage is the same uniform
            for (int prev = _VERTEX_SHADER; prev <= stage && !shared; prev++)
            {
                SpirvResourceList *pl = &ptr->spirv_resources_list[prev][location_res_types[k]];
                GLuint limit = (prev == stage) ? i : pl->count;

                for (GLuint j = 0; j < limit; j++)
                    if (pl->list[j].name && list->list[i].name &&
                        !strcmp(pl->list[j].name, list->list[i].name) &&
                        pl->list[j].location != MGL_NO_LOCATION)
                    {
                        list->list[i].location = pl->list[j].location;
                        shared = true;
                        break;
                    }
            }

            if (!shared)
            {
                GLuint n = list->list[i].array_size > 1 ? (GLuint)list->list[i].array_size : 1;
                bool mine = list->list[i].name && mglIsDriverUniform(list->list[i].name);
                GLuint at = freeLocations(used, n, mine ? MGL_GL_UNIFORM_LOCATIONS : 0);

                list->list[i].location = at;

                for (GLuint l = at; l < at + n && l < MAX_UNIFORM_LOCATIONS; l++)
                    used[l] = true;
            }
        }
    }

    // a struct leaf writes into the buffer its owner holds, so it needs the
    // owner's location once that is settled
    for (int stage = _VERTEX_SHADER; stage < _MAX_SHADER_TYPES; stage++)
    {
        SpirvResourceList *list = &ptr->spirv_resources_list[stage][SPVC_RESOURCE_TYPE_UNIFORM_CONSTANT];

        for (GLuint i = 0; i < list->count; i++)
        {
            if (list->list[i].offset < 0)
                continue;

            for (GLuint k = 0; k < list->count; k++)
                if (list->list[k].offset < 0 && list->list[k]._id == list->list[i]._id)
                {
                    list->list[i].binding = list->list[k].location;
                    break;
                }
        }
    }
}

// SPIR-V says what the tessellation domain looks like in its OpExecutionMode
// instructions. Both tessellation stages have to be read before either can be
// turned into MSL: the control shader's factor layout depends on the domain,
// which only the evaluation shader declares, and the evaluation shader needs
// the control point count, which only the control shader declares.
static void scanTessExecutionModes(Program *pptr, int stage)
{
    const unsigned *ir = pptr->spirv[stage].ir;
    size_t words = pptr->spirv[stage].size;
    size_t i = 5;   // past the SPIR-V header

    if (ir == NULL || words <= 5)
        return;

    while (i < words)
    {
        unsigned len = ir[i] >> 16;
        unsigned op = ir[i] & 0xFFFF;

        if (len == 0)
            break;

        // 16 is OpExecutionMode; its second operand is the mode itself
        if (op == 16 && len >= 3)
        {
            unsigned mode = ir[i + 2];

            switch (mode)
            {
                case SpvExecutionModeTriangles:
                case SpvExecutionModeQuads:
                case SpvExecutionModeIsolines:
                    if (stage == _TESS_EVALUATION_SHADER)
                        pptr->tess.patch_kind = mode;
                    break;

                case SpvExecutionModeSpacingEqual:
                case SpvExecutionModeSpacingFractionalEven:
                case SpvExecutionModeSpacingFractionalOdd:
                    pptr->tess.partition = mode;
                    break;

                case SpvExecutionModeVertexOrderCw:
                case SpvExecutionModeVertexOrderCcw:
                    pptr->tess.winding = mode;
                    break;

                case SpvExecutionModePointMode:
                    pptr->tess.point_mode = GL_TRUE;
                    break;

                case SpvExecutionModeOutputVertices:
                    if (stage == _TESS_CONTROL_SHADER && len >= 4)
                        pptr->tess.out_control_points = ir[i + 3];
                    break;

                default:
                    break;
            }
        }

        i += len;
    }
}

// ---------------------------------------------------------------------------
// Geometry shaders.
//
// geometry_shaders.c turned the stage into a compute shader and generated the
// vertex shader that draws what it writes. Both are plain GLSL, so they go
// through glslang here rather than through glCompileShader -- the application
// never saw them and has no shader object for them.
// ---------------------------------------------------------------------------

void initGLSLInput(GLMContext ctx, GLuint type, const char *src, glslang_input_t *input);

// Compiles one generated source into SPIR-V and then MSL, filling `out`.
static glslang_stage_t glslangStageFor(int stage)
{
    switch (stage)
    {
        case _TESS_CONTROL_SHADER:    return GLSLANG_STAGE_TESSCONTROL;
        case _TESS_EVALUATION_SHADER: return GLSLANG_STAGE_TESSEVALUATION;
        case _GEOMETRY_SHADER:        return GLSLANG_STAGE_GEOMETRY;
        case _FRAGMENT_SHADER:        return GLSLANG_STAGE_FRAGMENT;
        case _COMPUTE_SHADER:         return GLSLANG_STAGE_COMPUTE;
        case _TASK_SHADER:            return GLSLANG_STAGE_TASK;
        case _MESH_SHADER:            return GLSLANG_STAGE_MESH;
        default:                      return GLSLANG_STAGE_VERTEX;
    }
}

// glslang's default numbering hands each stage its locations in declaration
// order, so a control shader and an evaluation shader that list the same
// varyings in a different order never match. Its GLSL mapper matches them by
// name instead.
static bool mapProgramIO(glslang_program_t *prog, glslang_stage_t stage)
{
    glslang_mapper_t *mapper = glslang_glsl_mapper_create();
    glslang_resolver_t *resolver = mapper ? glslang_glsl_resolver_create(prog, stage) : NULL;
    bool ok;

    if (mapper == NULL || resolver == NULL)
    {
        glslang_glsl_mapper_delete(mapper);
        return glslang_program_map_io(prog) != 0;
    }

    ok = glslang_program_map_io_with_resolver_and_mapper(prog, resolver, mapper) != 0;
    glslang_glsl_resolver_delete(resolver);
    glslang_glsl_mapper_delete(mapper);

    return ok;
}

// A fresh compile of a stage's source, for linking a generated stage against.
// The real shader object has been linked already, and glslang will not link
// the same intermediate twice without complaint.
static glslang_shader_t *companionShader(GLMContext ctx, GLenum gl_type, const char *src)
{
    glslang_input_t input;
    glslang_shader_t *shader;

    if (src == NULL)
        return NULL;

    initGLSLInput(ctx, gl_type, src, &input);
    shader = glslang_shader_create(&input);

    if (shader == NULL)
        return NULL;

    glslang_shader_set_options(shader, GLSLANG_SHADER_VULKAN_RULES_RELAXED |
                                       GLSLANG_SHADER_AUTO_MAP_LOCATIONS |
                                       GLSLANG_SHADER_AUTO_MAP_BINDINGS);

    if (!glslang_shader_preprocess(shader, &input) || !glslang_shader_parse(shader, &input))
    {
        glslang_shader_delete(shader);
        return NULL;
    }

    return shader;
}
static void scanMsl(Spirv *sp);

static GLenum slotGLType(int slot)
{
    switch (slot)
    {
        case _VERTEX_SHADER:          return GL_VERTEX_SHADER;
        case _TESS_CONTROL_SHADER:    return GL_TESS_CONTROL_SHADER;
        case _TESS_EVALUATION_SHADER: return GL_TESS_EVALUATION_SHADER;
        case _GEOMETRY_SHADER:        return GL_GEOMETRY_SHADER;
        case _FRAGMENT_SHADER:        return GL_FRAGMENT_SHADER;
        default:                      return GL_COMPUTE_SHADER;
    }
}

static void deleteUnits(glslang_shader_t **units)
{
    for (int k = 0; units[k]; k++)
    {
        glslang_shader_delete(units[k]);
        units[k] = NULL;
    }
}

// A generated stage's SPIR-V depends only on its source, the stage it is
// linked against, and how glslang is set up for them.
static bool generatedCacheKey(GLMContext ctx, GLenum gl_type, const char *src, GLenum companion_type,
                              const char *companion_src, const char *const *unit_src, int unit_count, char hex[65])
{
    glslang_input_t in;
    MglHash h;

    if (!mglShaderCacheOn())
        return false;

    mglHashBegin(&h, "generated");
    mglHashU32(&h, gl_type);
    mglHashStr(&h, src);
    mglHashU32(&h, companion_type);
    mglHashStr(&h, companion_src);
    mglHashU32(&h, (uint32_t)unit_count);
    for (int k = 0; k < unit_count; k++)
        mglHashStr(&h, unit_src[k]);

    initGLSLInput(ctx, gl_type, src, &in);
    mglHashU32(&h, in.stage);
    mglHashU32(&h, in.client_version);
    mglHashU32(&h, in.target_language_version);
    mglHashU32(&h, (uint32_t)in.default_version);
    mglHashU32(&h, in.default_profile);
    mglHashU32(&h, in.messages);
    mglHashResource(&h, in.resource);
    mglHashEnd(&h, hex);
    return true;
}

static bool buildGeneratedStageInto(GLMContext ctx, Program *pptr, GLenum gl_type,
                                    int spirv_slot, Spirv *dest, const char *src, const char *entry,
                                    GLenum companion_type, const char *companion_src)
{
    glslang_input_t input;
    glslang_shader_t *shader = NULL;
    glslang_shader_t *companion = NULL;
    glslang_program_t *prog = NULL;
    glslang_stage_t stage;
    Spirv *sp = dest ? dest : (spirv_slot >= 0 ? &pptr->spirv[spirv_slot] : &pptr->gs_passthrough);
    char key[65];
    // a stage made of more than one shader object: the generated text stands
    // for the one with main, and the others go into the link as they are
    const char *unit_src[MGL_STAGE_EXTRA_UNITS] = { NULL };
    glslang_shader_t *units[MGL_STAGE_EXTRA_UNITS + 1] = { NULL };
    int unit_count = 0;

    // (as linkProgram kept them; a generated compute stage has none)
    if (pptr && spirv_slot >= 0 && spirv_slot < _MAX_SHADER_TYPES && gl_type == slotGLType(spirv_slot))
        for (int k = 0; k < MGL_STAGE_EXTRA_UNITS; k++)
            if (pptr->unit_src[spirv_slot][k])
                unit_src[unit_count++] = pptr->unit_src[spirv_slot][k];

    bool keyed = generatedCacheKey(ctx, gl_type, src, companion_type, companion_src, unit_src, unit_count, key);
    MglBlob cached = { 0 };
    bool hit = keyed && mglShaderCacheGet("generated", key, &cached);

    if (hit && !mglShaderCacheVerify())
    {
        uint32_t kind = mglBlobGetU32(&cached), n = mglBlobGetU32(&cached);
        unsigned int *words = n ? (unsigned int *)malloc(n * sizeof(unsigned int)) : NULL;

        if (words && mglBlobGet(&cached, words, n * sizeof(unsigned int)))
        {
            free(sp->ir);
            free(sp->msl_str);
            free(sp->entry_point);
            sp->msl_str = NULL;
            sp->entry_point = NULL;
            sp->stage = kind;
            sp->ir = words;
            sp->size = n;
            mglBlobFree(&cached);
            goto translate;
        }

        free(words);
        mglBlobFree(&cached);
        hit = false;
    }

    companion = companionShader(ctx, companion_type, companion_src);

    for (int k = 0; k < unit_count; k++)
        if ((units[k] = companionShader(ctx, gl_type, unit_src[k])) == NULL)
        {
            MGL_ERR("MGL Error: a shader object of program %u's stage would not compile again\n", pptr->name);
            glslang_shader_delete(companion);
            deleteUnits(units);
            return false;
        }

    initGLSLInput(ctx, gl_type, src, &input);
    stage = input.stage;

    shader = glslang_shader_create(&input);

    if (shader == NULL)
    {
        glslang_shader_delete(companion);
        deleteUnits(units);
        return false;
    }

    glslang_shader_set_options(shader, GLSLANG_SHADER_VULKAN_RULES_RELAXED |
                                       GLSLANG_SHADER_AUTO_MAP_LOCATIONS |
                                       GLSLANG_SHADER_AUTO_MAP_BINDINGS);

    if (!glslang_shader_preprocess(shader, &input) || !glslang_shader_parse(shader, &input))
    {
        MGL_ERR("MGL Error: generated %s shader would not compile:\n%s\n%s\n",
                gl_type == GL_COMPUTE_SHADER ? "compute" : "vertex",
                glslang_shader_get_info_log(shader), src);
        glslang_shader_delete(shader);
        glslang_shader_delete(companion);
        deleteUnits(units);

        return false;
    }

    prog = glslang_program_create();

    if (prog == NULL)
    {
        glslang_shader_delete(shader);
        glslang_shader_delete(companion);
        deleteUnits(units);
        return false;
    }

    glslang_program_add_shader(prog, shader);

    // linked with the stage it reads from, so glslang numbers the varyings
    // between them the same way it did for the real program
    if (companion)
        glslang_program_add_shader(prog, companion);

    for (int k = 0; units[k]; k++)
        glslang_program_add_shader(prog, units[k]);

    if (!glslang_program_link(prog, GLSLANG_MSG_DEFAULT_BIT) || !mapProgramIO(prog, stage))
    {
        // A stage that redeclares gl_PerVertex with fewer members will not
        // link against the generated reader of gl_in. With no varyings to
        // number, the generated stage stands on its own.
        bool retry = companion != NULL;

        if (!retry)
            MGL_ERR("MGL Error: generated shader would not link: %s\n",
                    glslang_program_get_info_log(prog));

        glslang_program_delete(prog);
        glslang_shader_delete(shader);
        glslang_shader_delete(companion);
        deleteUnits(units);
        mglBlobFree(&cached);

        // what the retry makes is kept under its own key
        return retry && buildGeneratedStageInto(ctx, pptr, gl_type, spirv_slot, dest, src, entry, 0, NULL);
    }

    glslang_program_SPIRV_generate(prog, stage);

    free(sp->ir);
    free(sp->msl_str);
    free(sp->entry_point);
    sp->ir = NULL;
    sp->msl_str = NULL;
    sp->entry_point = NULL;

    sp->stage = (GLuint)stage;
    sp->size = glslang_program_SPIRV_get_size(prog);
    sp->ir = (unsigned int *)malloc(sp->size * sizeof(unsigned));

    if (sp->ir == NULL)
    {
        glslang_program_delete(prog);
        glslang_shader_delete(shader);
        glslang_shader_delete(companion);
        deleteUnits(units);

        return false;
    }

    glslang_program_SPIRV_get(prog, sp->ir);

    // Fold the application's own main back into the generated one. Left as a
    // separate function, SPIRV-Cross hands it every uniform it touches as a
    // parameter, and Metal will not bind one of those across address spaces.
    {
        unsigned int *inlined = NULL;
        size_t n = 0;

        if (mglInlineSpirv(sp->ir, sp->size, &inlined, &n))
        {
            free(sp->ir);
            sp->ir = inlined;
            sp->size = (unsigned int)n;
        }
    }

    if (keyed)
    {
        MglBlob b = { 0 };

        mglBlobPutU32(&b, sp->stage);
        mglBlobPutU32(&b, (uint32_t)sp->size);
        mglBlobPut(&b, sp->ir, sp->size * sizeof(unsigned int));

        if (hit)
        {
            if (b.len != cached.len - cached.at || memcmp(b.data, cached.data + cached.at, b.len))
                MGL_ERR("MGL: shader cache: a generated stage of program %u made different SPIR-V\n", pptr->name);
        }
        else
            mglShaderCachePut("generated", key, &b);

        mglBlobFree(&b);
    }

    mglBlobFree(&cached);

translate:
    // parseSPIRVShaderToMetal reads the shader slot for its entry point name,
    // which a generated stage does not have, so it is compiled here instead

    // its stand-ins for gl_Layer and gl_ViewportIndex become real built-ins
    if (sp == &pptr->gs_passthrough)
        mglPatchGsPassthroughBuiltins(sp->ir, sp->size, MGL_GS_PRIMITIVE_ID_LOCATION);

    sp->msl_str = parseSPIRVShaderToMetal(ctx, pptr, spirv_slot >= 0 ? spirv_slot : _COMPUTE_SHADER,
                                          sp, entry);
    scanMsl(sp);

    glslang_program_delete(prog);
    glslang_shader_delete(shader);
    glslang_shader_delete(companion);
        deleteUnits(units);

    if (sp->msl_str == NULL)
        return false;

    return true;
}

static bool buildGeneratedStage(GLMContext ctx, Program *pptr, GLenum gl_type,
                                int spirv_slot, const char *src, const char *entry)
{
    return buildGeneratedStageInto(ctx, pptr, gl_type, spirv_slot, NULL, src, entry, 0, NULL);
}

GLint mglGetUniformLocation(GLMContext ctx, GLuint program, const GLchar *name);

// Rewrites the vertex stage to copy the recorded varyings into the feedback
// buffers, and rebuilds it. Leaves capture off rather than wrong when the
// shader records something MGL cannot lay out.
static GLint mslSlotForName(Program *pptr, int stage, const char *name);

// Which feedback buffers the capturing stage's own xfb qualifiers write,
// whichever stage that is.
static void noteShaderCapture(Program *pptr)
{
    static const int order[] = { _GEOMETRY_SHADER, _TESS_EVALUATION_SHADER, _VERTEX_SHADER };
    MglXfbItem items[64];
    GLint strides[MGL_XFB_MAX_BUFFERS];

    pptr->xfb_shader_buffers = 0;
    memset(pptr->xfb_shader_strides, 0, sizeof(pptr->xfb_shader_strides));

    for (unsigned i = 0; i < sizeof(order) / sizeof(order[0]); i++)
    {
        Shader *sh = pptr->shader_slots[order[i]];

        if (sh == NULL)
            continue;

        // without an xfb_ qualifier there is nothing to find, and no tree to make
        const char *text = mglShaderPreprocessed(sh);
        int n = text && !strstr(text, "xfb_") ? 0
              : mglXfbLayout(stageGlsl(pptr, order[i], 0), items, 64, strides, MGL_XFB_MAX_BUFFERS);

        for (int b = 0; n > 0 && b < MGL_XFB_MAX_BUFFERS; b++)
            pptr->xfb_shader_strides[b] = strides[b];

        // a buffer with only a stride and nothing captured into it needs no buffer bound
        for (int k = 0; k < n; k++)
            if (items[k].buffer >= 0 && items[k].buffer < MGL_XFB_MAX_BUFFERS)
                pptr->xfb_shader_buffers |= 1u << items[k].buffer;
        break;
    }
}

static void linkTransformCapture(GLMContext ctx, Program *pptr)
{
    Shader *vs = pptr->shader_slots[_VERTEX_SHADER];
    char entry[128];

    mglFreeCaptureInfo(&pptr->xfb);

    noteShaderCapture(pptr);

    if (vs == NULL || vs->src == NULL)
        return;

    // the stage that records is the last one before the rasteriser; MGL
    // captures from the vertex stage, which is where it is when there is no
    // tessellation or geometry stage in the way
    if (pptr->tess.active || pptr->geom_shader)
    {
        MGL_INFO("MGL INFO: transform feedback past a tessellation or geometry "
                 "stage is not captured yet\n");
        return;
    }

    if (!mglBuildTransformCapture(vs->pp_src ? vs->pp_src : vs->src, stageGlsl(pptr, _VERTEX_SHADER, 0),
                                  pptr->xfb_varyings, pptr->xfb_varying_count,
                                  pptr->xfb_buffer_mode, "gl_VertexID - mglBase + gl_InstanceID * mglCount",
                                  &pptr->xfb))
        return;

    snprintf(entry, sizeof(entry), "mgl_vertex_main");

    if (!buildGeneratedStage(ctx, pptr, GL_VERTEX_SHADER, _VERTEX_SHADER,
                             pptr->xfb.rewritten_src, entry))
    {
        mglFreeCaptureInfo(&pptr->xfb);
        return;
    }

    for (int b = 0; b < pptr->xfb.buffer_count; b++)
    {
        char name[64];

        snprintf(name, sizeof(name), "MglXfbB%d", b);
        pptr->xfb.buffer_slot[b] = mslSlotForName(pptr, _VERTEX_SHADER, name);
    }
}

// The capture's own uniforms only have locations once the whole program has
// been numbered, so this runs after assignUniformLocations rather than with
// the rewrite above.
static void resolveTransformCaptureUniforms(Program *pptr)
{
    if (pptr->xfb.rewritten_src == NULL)
        return;

    pptr->xfb.on_loc = mglFindUniformByName(pptr, "mglXfbOnU");
    pptr->xfb.base_loc = mglFindUniformByName(pptr, "mglXfbBaseU");
    pptr->xfb.count_loc = mglFindUniformByName(pptr, "mglXfbCountU");
}

// Where SPIRV-Cross put a generated storage block in a stage's Metal buffer
// slots, or -1 when the shader turned out not to use it.
static GLint mslSlotForName(Program *pptr, int stage, const char *name)
{
    SpirvResourceList *l = &pptr->spirv_resources_list[stage][SPVC_RESOURCE_TYPE_STORAGE_BUFFER];

    for (GLuint i = 0; i < l->count; i++)
        if (l->list[i].name && !strcmp(l->list[i].name, name))
            return (GLint)l->list[i].msl_index;

    return -1;
}

// A vertex stage that writes gl_CullDistance, with nothing after it to
// apply the distances, draws through a twin with a geometry stage that does
// (cull_distance.c); the link only notes the array's size.
static void linkCullProgram(Program *pptr)
{
    Shader *vs = pptr->shader_slots[_VERTEX_SHADER];

    pptr->cull.count = 0;

    if (vs == NULL || vs->src == NULL || pptr->geom_shader || pptr->tess.active)
        return;

    // the application's own macros can hide the array's size, so this reads
    // the preprocessed source when there is one
    pptr->cull.count = mglCullDistanceSize(vs->pp_src ? vs->pp_src : vs->src);
}

bool linkAndCompileProgramToMetal(GLMContext ctx, Program *pptr, int stage, bool modes_only);

// Transform feedback behind a geometry stage: work out what to copy out of
// the emitted vertices, and into which buffers.
static void linkGeometryCapture(Program *pptr)
{
    // a stand-in geometry stage records what the stage before it wrote: the
    // evaluation stage, or a twin's vertex stage (wide_lines.c, cull_distance.c)
    int writer = pptr->shader_slots[_TESS_EVALUATION_SHADER] ? _TESS_EVALUATION_SHADER : _VERTEX_SHADER;
    Shader *gs = pptr->synthetic_gs ? pptr->shader_slots[writer] : pptr->geom_shader;
    MglXfbItem items[64];
    GLint strides[MGL_XFB_MAX_BUFFERS];
    GLboolean from_shader = GL_FALSE;
    GLuint table[3 * 256];
    int n, words;

    mglFreeCaptureInfo(&pptr->xfb);
    noteShaderCapture(pptr);

    if (gs == NULL)
        return;

    glslang_shader_t *gs_glsl = pptr->synthetic_gs ? stageGlsl(pptr, writer, 0)
                              : gs == pptr->shader_slots[_GEOMETRY_SHADER] ? stageGlsl(pptr, _GEOMETRY_SHADER, 0)
                              : mglShaderTree(_ctx, gs);

    n = mglTransformCaptureItems(gs->pp_src ? gs->pp_src : gs->src, gs_glsl,
                                 pptr->xfb_varyings, pptr->xfb_varying_count, pptr->xfb_buffer_mode,
                                 items, 64, strides, &from_shader);

    if (n <= 0)
    {
        if (pptr->xfb_varying_count > 0)
        {
            pptr->link_status = GL_FALSE;
            pptr->validate_status = GL_FALSE;
            free(pptr->log);
            pptr->log = strdup(
                "link failed: the geometry shader's varyings could not be matched for transform feedback\n");
        }
        return;
    }

    // GLSL 4.60 section 4.4.2.1: one buffer records one stream
    {
        int stream_of[MGL_XFB_MAX_BUFFERS];

        for (int b = 0; b < MGL_XFB_MAX_BUFFERS; b++)
            stream_of[b] = -1;

        for (int i = 0; i < n; i++)
        {
            int b = items[i].buffer, st = (int)mglGsItemStream(&pptr->geom, &items[i]);

            if (b < 0 || b >= MGL_XFB_MAX_BUFFERS)
                continue;

            if (stream_of[b] >= 0 && stream_of[b] != st)
            {
                pptr->link_status = GL_FALSE;
                pptr->validate_status = GL_FALSE;
                free(pptr->log);
                pptr->log = strdup("link failed: outputs of different vertex streams are recorded into the "
                                   "same transform feedback buffer\n");
                return;
            }

            stream_of[b] = st;
        }
    }

    words = mglGsGatherTable(&pptr->geom, items, n, table, 256);

    if (words <= 0)
    {
        MGL_INFO("MGL INFO: transform feedback of this geometry shader's outputs is not supported\n");
        if (pptr->xfb_varying_count > 0)
        {
            pptr->link_status = GL_FALSE;
            pptr->validate_status = GL_FALSE;
            free(pptr->log);
            pptr->log = strdup(
                "link failed: the geometry shader's outputs could not be captured for transform feedback\n");
        }
        return;
    }

    pptr->xfb.gather = (GLuint *)malloc(sizeof(GLuint) * 3 * (size_t)words);

    if (pptr->xfb.gather == NULL)
        return;

    memcpy(pptr->xfb.gather, table, sizeof(GLuint) * 3 * (size_t)words);
    pptr->xfb.gather_words = words;

    for (int i = 0; i < n; i++)
        if (items[i].buffer >= 0 && items[i].buffer < MGL_XFB_MAX_BUFFERS)
            pptr->xfb.buffer_stream[items[i].buffer] = mglGsItemStream(&pptr->geom, &items[i]);
    pptr->xfb.varying_count = n;
    pptr->xfb.from_shader = from_shader;

    for (int b = 0; b < MGL_XFB_MAX_BUFFERS; b++)
    {
        pptr->xfb.stride_bytes[b] = strides[b];

        if (strides[b] > 0)
            pptr->xfb.buffer_count = b + 1;
    }
}

// A tessellation shader that ignores a built-in the stage before it writes is
// rebuilt with a read of it, so the two lay out the buffer between them the
// same way.
static bool linkStageToMetal(GLMContext ctx, Program *pptr, int stage)
{
    bool tcs = stage == _TESS_CONTROL_SHADER;

    if ((stage == _TESS_EVALUATION_SHADER || tcs) && pptr->tess.active)
    {
        bool from_control = !tcs && pptr->tess.has_control;
        Shader *sh = pptr->shader_slots[stage];
        Shader *w = from_control ? pptr->shader_slots[_TESS_CONTROL_SHADER]
                                 : pptr->shader_slots[_VERTEX_SHADER];
        const char *tsrc = sh->pp_src ? sh->pp_src : sh->src;
        const char *wsrc = w ? (w->pp_src ? w->pp_src : w->src) : NULL;
        char *touched = (tsrc && wsrc) ? mglTouchTessInputs(tsrc, wsrc, from_control) : NULL;

        if (touched)
        {
            char entry[128];
            bool ok;

            snprintf(entry, sizeof(entry), "%s", tcs ? "mgl_tess_control_main" : "mgl_tess_evaluation_main");
            ok = buildGeneratedStageInto(ctx, pptr, tcs ? GL_TESS_CONTROL_SHADER : GL_TESS_EVALUATION_SHADER,
                                         stage, NULL, touched, entry,
                                         from_control ? GL_TESS_CONTROL_SHADER : GL_VERTEX_SHADER, wsrc);
            free(touched);

            if (ok)
                scanTessExecutionModes(pptr, stage);

            return ok;
        }
    }

    return linkAndCompileProgramToMetal(ctx, pptr, stage, false);
}

// With tessellation ahead of it, the evaluation stage feeds the geometry stage
// instead: isolines as points or line segments from a quad grid, triangles and
// quads from the CPU tessellator.
static bool linkTessGeometryProgram(GLMContext ctx, Program *pptr)
{
    Shader *tes = pptr->shader_slots[_TESS_EVALUATION_SHADER];
    char entry[128];
    char *captured;
    bool ok;

    const char *tsrc = tes->pp_src ? tes->pp_src : tes->src;
    int kind = mglTesIsolineKind(tsrc);
    int domain, spacing;
    bool cw, points;

    mglTesLayout(tsrc, &domain, &spacing, &cw, &points);

    // point mode feeds a points shader, isolines a lines one, and triangles
    // and quads a triangles one
    GLenum wants = points ? GL_POINTS : domain == 2 ? GL_LINES : GL_TRIANGLES;

    // GL makes this a draw error, not a link error, so it links and the
    // draws are refused
    pptr->tess_geom_mismatch = pptr->geom.in_primitive != wants;

    // nothing will draw, but the stages are still built so their uniforms
    // are active; one that will not build changes nothing
    if (pptr->tess_geom_mismatch)
    {
        char e[128];

        linkAndCompileProgramToMetal(ctx, pptr, _VERTEX_SHADER, false);

        if (pptr->tess.has_control)
            linkStageToMetal(ctx, pptr, _TESS_CONTROL_SHADER);

        linkStageToMetal(ctx, pptr, _TESS_EVALUATION_SHADER);
        snprintf(e, sizeof e, "mgl_geometry_main");
        buildGeneratedStage(ctx, pptr, GL_COMPUTE_SHADER, _GEOMETRY_SHADER, pptr->geom.compute_src, e);
        return true;
    }

    bool general = domain >= 0;

    {
        Shader *w = pptr->tess.has_control ? pptr->shader_slots[_TESS_CONTROL_SHADER]
                                           : pptr->shader_slots[_VERTEX_SHADER];
        const char *wsrc = w ? (w->pp_src ? w->pp_src : w->src) : NULL;
        char *touched = wsrc ? mglTouchTessInputs(tsrc, wsrc, pptr->tess.has_control) : NULL;

        captured = general ? mglAddTessGeneralCapture(touched ? touched : tsrc, &pptr->geom)
                           : mglAddTessPointCapture(touched ? touched : tsrc, &pptr->geom);
        free(touched);
    }

    if (captured == NULL)
    {
        MGL_ERR("MGL Error: the evaluation shader could not be rewritten for the geometry stage\n");
        return false;
    }

    pptr->tess.isoline_segments = kind == 2;
    pptr->tess.general = general;
    pptr->tess.gen_domain = domain;
    pptr->tess.gen_spacing = spacing;
    pptr->tess.gen_cw = cw;
    pptr->tess.gen_points = points;

    // the control shader writes its levels in quad layout, which the CPU reads
    if (general)
        pptr->tess.patch_kind = SpvExecutionModeQuads;

    if (pptr->tess.has_control)
        linkAndCompileProgramToMetal(ctx, pptr, _TESS_CONTROL_SHADER, true);
    else
        pptr->tess.out_control_points = (GLuint)ctx->state.var.patch_vertices;

    pptr->tess.patch_kind = SpvExecutionModeQuads;
    pptr->tess.quad_isolines = !general;

    snprintf(entry, sizeof(entry), "mgl_tess_evaluation_main");
    {
        Shader *before = pptr->tess.has_control ? pptr->shader_slots[_TESS_CONTROL_SHADER]
                                                : pptr->shader_slots[_VERTEX_SHADER];

        ok = buildGeneratedStageInto(ctx, pptr, GL_TESS_EVALUATION_SHADER, _TESS_EVALUATION_SHADER, NULL,
                                     captured, entry,
                                     pptr->tess.has_control ? GL_TESS_CONTROL_SHADER : GL_VERTEX_SHADER,
                                     before ? (before->pp_src ? before->pp_src : before->src) : NULL);
    }
    free(captured);

    if (!ok)
        return false;

    scanTessExecutionModes(pptr, _TESS_EVALUATION_SHADER);

    if (!linkAndCompileProgramToMetal(ctx, pptr, _VERTEX_SHADER, false))
        return false;

    if (pptr->tess.has_control && !linkStageToMetal(ctx, pptr, _TESS_CONTROL_SHADER))
        return false;

    snprintf(entry, sizeof(entry), "mgl_geometry_main");

    if (!buildGeneratedStage(ctx, pptr, GL_COMPUTE_SHADER, _GEOMETRY_SHADER,
                             pptr->geom.compute_src, entry))
        return false;

    snprintf(entry, sizeof(entry), "gs_passthrough_%d", pptr->name);

    if (!buildGeneratedStage(ctx, pptr, GL_VERTEX_SHADER, -1,
                             pptr->geom.passthrough_src, entry))
        return false;

    pptr->geom.vs_in_slot     = mslSlotForName(pptr, _TESS_EVALUATION_SHADER, "MglGsInB");
    pptr->geom.tes_gen_slot   = general ? mslSlotForName(pptr, _TESS_EVALUATION_SHADER, "MglTessGenB") : -1;
    pptr->geom.gs_in_slot     = mslSlotForName(pptr, _GEOMETRY_SHADER, "MglGsInB");
    pptr->geom.gs_out_slot    = mslSlotForName(pptr, _GEOMETRY_SHADER, "MglGsOutB");
    pptr->geom.gs_index_slot  = mslSlotForName(pptr, _GEOMETRY_SHADER, "MglGsIdxB");
    pptr->geom.pass_out_slot  = mslSlotForName(pptr, _COMPUTE_SHADER, "MglGsOutB");
    pptr->geom.pass_wide_slot = mslSlotForName(pptr, _COMPUTE_SHADER, "MglGsWideB");

    linkGeometryCapture(pptr);

    return pptr->geom.vs_in_slot >= 0 && pptr->geom.gs_in_slot >= 0 &&
           pptr->geom.gs_out_slot >= 0 && pptr->geom.pass_out_slot >= 0;
}

// Builds the three pieces a geometry program needs: the vertex stage with its
// capture, the geometry stage as compute, and the vertex stage that draws the
// result. Returns false if any of them will not build.
static bool linkGeometryProgram(GLMContext ctx, Program *pptr)
{
    Shader *gs = pptr->geom_shader;
    Shader *vs = pptr->shader_slots[_VERTEX_SHADER];
    char entry[128];
    char *captured;
    bool ok;

    if (gs == NULL || gs->src == NULL)
        return false;

    mglFreeGeometryInfo(&pptr->geom);

    // the preprocessed source, like the cull rewrite above -- macros decide
    // max_vertices and which #ifdef branch of the varyings is real
    if (!mglRewriteGeometryShader(gs->pp_src ? gs->pp_src : gs->src, &pptr->geom, pptr->synthetic_gs != NULL))
    {
        MGL_ERR("MGL Error: geometry shader %u is not a shape MGL can rewrite:\n%s\n", gs->name,
                gs->pp_src ? gs->pp_src : gs->src);
        return false;
    }

    if (vs == NULL || vs->src == NULL)
    {
        MGL_ERR("MGL Error: a geometry shader needs a vertex shader to feed it\n");
        return false;
    }

    if (pptr->tess.active)
        return linkTessGeometryProgram(ctx, pptr);

    // the vertex stage writes its output where the geometry stage will read it
    captured = mglAddGeometryCapture(vs->pp_src ? vs->pp_src : vs->src, &pptr->geom);

    if (captured == NULL)
        return false;

    snprintf(entry, sizeof(entry), "mgl_vertex_main");
    ok = buildGeneratedStage(ctx, pptr, GL_VERTEX_SHADER, _VERTEX_SHADER, captured, entry);
    free(captured);

    if (!ok)
        return false;

    snprintf(entry, sizeof(entry), "mgl_geometry_main");

    if (!buildGeneratedStage(ctx, pptr, GL_COMPUTE_SHADER, _GEOMETRY_SHADER,
                             pptr->geom.compute_src, entry))
        return false;

    snprintf(entry, sizeof(entry), "gs_passthrough_%d", pptr->name);

    if (!buildGeneratedStage(ctx, pptr, GL_VERTEX_SHADER, -1,
                             pptr->geom.passthrough_src, entry))
        return false;

    // find where each generated buffer ended up, so the draw can bind them
    pptr->geom.vs_in_slot     = mslSlotForName(pptr, _VERTEX_SHADER, "MglGsInB");
    pptr->geom.gs_in_slot     = mslSlotForName(pptr, _GEOMETRY_SHADER, "MglGsInB");
    pptr->geom.gs_out_slot    = mslSlotForName(pptr, _GEOMETRY_SHADER, "MglGsOutB");
    pptr->geom.gs_index_slot  = mslSlotForName(pptr, _GEOMETRY_SHADER, "MglGsIdxB");
    pptr->geom.pass_out_slot  = mslSlotForName(pptr, _COMPUTE_SHADER, "MglGsOutB");
    pptr->geom.pass_wide_slot = mslSlotForName(pptr, _COMPUTE_SHADER, "MglGsWideB");

    linkGeometryCapture(pptr);

    return pptr->geom.vs_in_slot >= 0 && pptr->geom.gs_in_slot >= 0 &&
           pptr->geom.gs_out_slot >= 0 && pptr->geom.pass_out_slot >= 0;
}

// a failed stage lets go of the glslang program it made
#define LINK_FAIL(_type_) do { glslang_program_delete(glsl_program); ERROR_RETURN_VALUE(_type_, false); } while (0)

// The work group sizes and outputs of the mesh stages, from their SPIR-V
// execution modes.
// what the renderer asks of the MSL on every draw, found once here
static void scanMsl(Spirv *sp)
{
    const char *m = sp->msl_str;

    sp->msl_flags = 0;
    if (m == NULL)
        return;
    if (strstr(m, "spvTexParams"))
        sp->msl_flags |= MGL_MSL_TEX_PARAMS;
    if (strstr(m, "[[depth("))
        sp->msl_flags |= MGL_MSL_WRITES_DEPTH;
    if (strstr(m, "[[point_size]]"))
        sp->msl_flags |= MGL_MSL_POINT_SIZE;
    if (strstr(m, "render_target_array_index") || strstr(m, "viewport_array_index"))
        sp->msl_flags |= MGL_MSL_LAYER_VIEWPORT;
    if (strstr(m, "#if gl_MGLPageChecks\n"))
        sp->msl_flags |= MGL_MSL_PAGE_CHECKS;
    // SPIRV-Cross fences its depth fix-up with #ifndef (RUNTIME_CLIP_DEPTH),
    // renamed by mglFenceMsl
    if (strstr(m, "#ifndef gl_MGLClipZeroToOne\n"))
        sp->msl_flags |= MGL_MSL_CLIP_ZERO_TO_ONE;
    if (strstr(m, "#ifndef gl_MGLTexWrap\n"))
        sp->msl_flags |= MGL_MSL_TEX_WRAP;
    if (strstr(m, "#if " MGL_COVERAGE_MACRO "\n") || strstr(m, "if (" MGL_COVERAGE_MACRO " && "))
        sp->msl_flags |= MGL_MSL_COVERAGE;
}

// Size and alignment of a SPIR-V type as Metal lays it out, erring large;
// 0 for a type this does not know.
static size_t spirvTypeSize(const unsigned int *w, const size_t *def, unsigned int bound, unsigned int id,
                            size_t *align, int depth)
{
    const unsigned int *t;
    size_t s, a, sub;

    if (id >= bound || def[id] == 0 || depth > 16)
        return 0;

    t = w + def[id];
    switch (t[0] & 0xffff)
    {
        case 20:                            // OpTypeBool
            *align = 4;
            return 4;
        case 21: case 22:                   // OpTypeInt, OpTypeFloat
            *align = t[2] / 8;
            return t[2] / 8;
        case 23:                            // OpTypeVector
            s = spirvTypeSize(w, def, bound, t[2], &a, depth + 1) * (t[3] == 3 ? 4 : t[3]);
            *align = s;
            return s;
        case 24:                            // OpTypeMatrix
            s = spirvTypeSize(w, def, bound, t[2], &a, depth + 1);
            *align = a;
            return s * t[3];
        case 28:                            // OpTypeArray
        {
            const unsigned int *len = t[3] < bound && def[t[3]] ? w + def[t[3]] : NULL;

            s = spirvTypeSize(w, def, bound, t[2], &a, depth + 1);
            if (s == 0 || len == NULL || (len[0] & 0xffff) != 43)
                return 0;
            *align = a;
            return ((s + a - 1) / a * a) * len[3];
        }
        case 30:                            // OpTypeStruct
        {
            size_t off = 0, max_align = 1;

            for (unsigned int m = 2; m < (t[0] >> 16); m++)
            {
                if ((sub = spirvTypeSize(w, def, bound, t[m], &a, depth + 1)) == 0)
                    return 0;
                off = (off + a - 1) / a * a + sub;
                max_align = a > max_align ? a : max_align;
            }
            *align = max_align;
            return (off + max_align - 1) / max_align * max_align;
        }
    }
    return 0;
}

// the task payload's size, from the variable in TaskPayloadWorkgroupEXT
static size_t spirvPayloadSize(const unsigned int *w, size_t n)
{
    unsigned int bound = n > 3 ? w[3] : 0;
    size_t *def, size = 0, align;

    if (w == NULL || bound == 0 || (def = calloc(bound, sizeof *def)) == NULL)
        return 0;

    for (size_t i = 5; i < n;)
    {
        unsigned int op = w[i] & 0xffff, len = w[i] >> 16;

        if (len == 0 || i + len > n)
            break;
        // type and constant results are the first word after the opcode, or the second
        if (op >= 19 && op <= 39 && len >= 2 && w[i + 1] < bound)
            def[w[i + 1]] = i;
        else if (op == 43 && len >= 3 && w[i + 2] < bound)
            def[w[i + 2]] = i;
        i += len;
    }

    for (size_t i = 5; i < n;)
    {
        unsigned int op = w[i] & 0xffff, len = w[i] >> 16;

        if (len == 0 || i + len > n)
            break;
        if (op == 59 && len >= 4 && w[i + 3] == 5402 && w[i + 1] < bound && def[w[i + 1]])
        {
            const unsigned int *ptr = w + def[w[i + 1]];

            if ((ptr[0] & 0xffff) == 32)    // OpTypePointer
                size = spirvTypeSize(w, def, bound, ptr[3], &align, 0);
            break;
        }
        i += len;
    }

    free(def);
    return size;
}

static void scanMeshModes(Program *pptr)
{
    memset(&pptr->mesh, 0, sizeof pptr->mesh);

    for (int stage = _TASK_SHADER; stage <= _MESH_SHADER; stage++)
    {
        const unsigned int *w = pptr->spirv[stage].ir;
        size_t n = pptr->spirv[stage].size;
        GLuint *size = stage == _TASK_SHADER ? pptr->mesh.task_size : pptr->mesh.mesh_size;

        for (size_t i = 5; w && i < n;)
        {
            unsigned int op = w[i] & 0xffff, len = w[i] >> 16;

            if (len == 0 || i + len > n)
                break;

            if (op == 16 && len >= 3)       // OpExecutionMode
            {
                switch (w[i + 2])
                {
                    case 17:                // LocalSize
                        if (len >= 6)
                            size[0] = w[i + 3], size[1] = w[i + 4], size[2] = w[i + 5];
                        break;
                    case 26: if (len >= 4) pptr->mesh.max_vertices = w[i + 3]; break;
                    case 5270: if (len >= 4) pptr->mesh.max_primitives = w[i + 3]; break;
                    case 27: pptr->mesh.output_type = GL_POINTS; break;
                    case 5269: pptr->mesh.output_type = GL_LINES; break;
                    case 5298: pptr->mesh.output_type = GL_TRIANGLES; break;
                }
            }

            i += len;
        }
    }

    pptr->mesh.payload_size = (GLuint)spirvPayloadSize(pptr->spirv[_TASK_SHADER].ir, pptr->spirv[_TASK_SHADER].size);
}

// What glslang parses for each unit a stage links, and how, which is all the
// SPIR-V it makes depends on. False when a unit is missing, for the link to report.
static bool spirvCacheKey(GLMContext ctx, Program *pptr, int stage, char hex[65])
{
    MglHash h;
    // without copies, a link from the cache reads the text a copy would be made from
    bool copies = !pptr->link_from_cache;

    if (!mglShaderCacheOn())
        return false;

    mglHashBegin(&h, "spirv");
    mglHashU32(&h, (uint32_t)stage);
    mglHashU32(&h, stage == _FRAGMENT_SHADER && pptr->geom_shader && pptr->geom.writes_primitive_id);

    for (int s = 0; s < _MAX_SHADER_TYPES; s++)
    {
        for (int k = 0; k < 1 + MGL_STAGE_EXTRA_UNITS; k++)
        {
            Shader *sh = k == 0 ? pptr->shader_slots[s] : pptr->also_attached[s][k - 1];

            if (sh == NULL)
                break;

            glslang_shader_t *g = copies ? stageGlsl(pptr, s, k) : NULL;
            const char *text = copies ? (g ? glslang_shader_get_preprocessed_code(g) : NULL) : mglShaderPreprocessed(sh);
            glslang_input_t in;

            if (sh->log || text == NULL)
                return false;

            initGLSLInput(ctx, sh->type, text, &in);

            mglHashU32(&h, (uint32_t)(s * 16 + k));
            mglHashU32(&h, sh->type);
            mglHashU32(&h, !copies || g == pptr->link_glsl[s][k] ? 1 : g == pptr->kept_glsl[s][k] ? 2 : 3);
            mglHashStr(&h, text);
            mglHashU32(&h, in.stage);
            mglHashU32(&h, in.client_version);
            mglHashU32(&h, in.target_language_version);
            mglHashU32(&h, (uint32_t)in.default_version);
            mglHashU32(&h, in.default_profile);
            mglHashU32(&h, (uint32_t)in.force_default_version_and_profile);
            mglHashU32(&h, (uint32_t)in.forward_compatible);
            mglHashU32(&h, in.messages);
            mglHashResource(&h, in.resource);
        }
    }

    mglHashEnd(&h, hex);
    return true;
}

// --- a whole link from the shader cache ------------------------------------------

// MglResource is its name, then plain ints up to num_active, then active.
_Static_assert(offsetof(MglResource, num_active) - offsetof(MglResource, type) == 19 * sizeof(GLint),
               "MglResource changed; update putTable and getTable");

static void putTable(MglBlob *b, const MglResourceTable *t)
{
    for (int k = 0; k < MGL_RES_KINDS; k++)
    {
        mglBlobPutU32(b, (uint32_t)t->count[k]);

        for (GLint i = 0; i < t->count[k]; i++)
        {
            const MglResource *r = &t->list[k][i];
            GLint n = r->active ? r->num_active : 0;

            mglBlobPutStr(b, r->name);
            mglBlobPut(b, &r->type, offsetof(MglResource, num_active) - offsetof(MglResource, type) + sizeof(GLint));
            mglBlobPutU32(b, (uint32_t)n);
            mglBlobPut(b, r->active, (size_t)n * sizeof(GLint));
        }
    }
}

static bool getTable(MglBlob *b, MglResourceTable *t)
{
    memset(t, 0, sizeof *t);

    for (int k = 0; k < MGL_RES_KINDS && !b->bad; k++)
    {
        GLint count = (GLint)mglBlobGetU32(b);

        if (count < 0 || count > 65536 || (t->list[k] = (MglResource *)calloc(count ? count : 1, sizeof(MglResource))) == NULL)
            return false;

        for (GLint i = 0; i < count && !b->bad; i++)
        {
            MglResource *r = &t->list[k][i];

            t->count[k] = i + 1;
            r->name = mglBlobGetStr(b);
            mglBlobGet(b, &r->type, offsetof(MglResource, num_active) - offsetof(MglResource, type) + sizeof(GLint));

            uint32_t n = mglBlobGetU32(b);

            r->active = NULL;
            if (n && n < 65536 && (r->active = (GLint *)malloc(n * sizeof(GLint))))
                mglBlobGet(b, r->active, n * sizeof(GLint));
            else if (n)
                b->bad = true;
        }
    }

    return !b->bad;
}

// A program of one vertex and one fragment shader that linked before with
// the same text needs nothing from glslang: the SPIR-V of both stages and what
// reflection found are in the shader cache. The key is kept for the link to
// store them under when they are not.
static bool linkFromCache(GLMContext ctx, Program *pptr)
{
    Shader *pair[2] = { pptr->shader_slots[_VERTEX_SHADER], pptr->shader_slots[_FRAGMENT_SHADER] };
    MglBlob b = { 0 };
    MglHash h;
    char key[65];
    bool ok = true;

    pptr->cache_key[0] = 0;

    if (!mglShaderCacheOn() || pptr->xfb_varying_count > 0)
        return false;

    for (int s = 0; s < _MAX_SHADER_TYPES; s++)
        if ((s != _VERTEX_SHADER && s != _FRAGMENT_SHADER && pptr->shader_slots[s]) || pptr->also_attached[s][0])
            return false;

    mglHashBegin(&h, "program");

    for (int i = 0; i < 2; i++)
    {
        Shader *sh = pair[i];
        glslang_input_t in;

        if (!mglShaderCompiled(sh) || sh->spirv_binary || strstr(sh->src, "xfb_") ||
            strstr(mglShaderPreprocessed(sh), "xfb_"))
            return false;

        initGLSLInput(ctx, sh->type, mglShaderPreprocessed(sh), &in);
        mglHashU32(&h, sh->type);
        mglHashStr(&h, mglShaderPreprocessed(sh));
        mglHashStr(&h, sh->src);
        mglHashStr(&h, sh->pp_src);
        mglHashU32(&h, in.client_version);
        mglHashU32(&h, (uint32_t)in.default_version);
        mglHashU32(&h, in.default_profile);
        mglHashResource(&h, in.resource);
    }

    mglHashEnd(&h, pptr->cache_key);

    if (mglShaderCacheVerify())
        return false;

    pptr->link_from_cache = GL_TRUE;

    for (int stage = _VERTEX_SHADER; stage <= _FRAGMENT_SHADER && ok; stage++)
    {
        if (pptr->shader_slots[stage] == NULL)
            continue;

        ok = spirvCacheKey(ctx, pptr, stage, key) && mglShaderCacheGet("spirv", key, &b);
        mglBlobFree(&b);
    }

    ok = ok && mglShaderCacheGet("reflect", pptr->cache_key, &b);
    mglBlobFree(&b);
    pptr->link_from_cache = GL_FALSE;

    return ok;
}

bool linkAndCompileProgramToMetal(GLMContext ctx, Program *pptr, int stage, bool modes_only)
{
    glslang_program_t *glsl_program;
    int err;

    /* Safety check: ensure we have a shader for this stage */
    if (!pptr->shader_slots[stage]) {
        return false;
    }

    // Clean up old resources
    if (pptr->spirv[stage].ir) {
        free(pptr->spirv[stage].ir);
        pptr->spirv[stage].ir = NULL;
    }
    if (pptr->spirv[stage].msl_str) {
        free(pptr->spirv[stage].msl_str);
        pptr->spirv[stage].msl_str = NULL;
    }
    if (pptr->spirv[stage].entry_point) {
        free(pptr->spirv[stage].entry_point);
        pptr->spirv[stage].entry_point = NULL;
    }
    if (pptr->spirv[stage].mtl_function) {
        CFRelease(pptr->spirv[stage].mtl_function);
        pptr->spirv[stage].mtl_function = NULL;
    }
    if (pptr->spirv[stage].mtl_compute_pipeline) {
        CFRelease(pptr->spirv[stage].mtl_compute_pipeline);
        pptr->spirv[stage].mtl_compute_pipeline = NULL;
    }
    if (pptr->spirv[stage].mtl_library) {
        CFRelease(pptr->spirv[stage].mtl_library);
        pptr->spirv[stage].mtl_library = NULL;
    }

    unsigned long long link_start = mglBuildTimeStart();
    char spirv_key[65];
    MglBlob cached = { 0 };
    bool keyed, hit;

    glsl_program = NULL;

    if (pptr->link_from_cache)
    {
        uint32_t n = 0;
        unsigned int *words = NULL;

        if (spirvCacheKey(ctx, pptr, stage, spirv_key) && mglShaderCacheGet("spirv", spirv_key, &cached))
        {
            n = mglBlobGetU32(&cached);
            words = n ? (unsigned int *)malloc(n * sizeof(unsigned int)) : NULL;
        }

        if (words && mglBlobGet(&cached, words, n * sizeof(unsigned int)))
        {
            free(pptr->spirv[stage].ir);
            pptr->spirv[stage].ir = words;
            pptr->spirv[stage].size = n;
            mglBlobFree(&cached);
            goto have_spirv;
        }

        // checked before the link started, so only a damaged entry gets here
        free(words);
        mglBlobFree(&cached);
        ERROR_RETURN_VALUE(GL_INVALID_OPERATION, false);
    }

    MGL_INFO("MGL DEBUG: Creating glslang program for stage %d\n", stage);
    glsl_program = glslang_program_create();

    if (glsl_program == NULL)
    {
        MGL_ERR("MGL Error: %s: glslang would not create a program\n", __FUNCTION__);
        ERROR_RETURN_VALUE(GL_OUT_OF_MEMORY, false);
    }
    MGL_INFO("MGL DEBUG: Created glslang program %p\n", (void*)glsl_program);

    // shaders to glsl program
    MGL_INFO("MGL DEBUG: Adding shaders to program\n");
    if (!addShadersToProgram(ctx, pptr, glsl_program))
    {
        LINK_FAIL(GL_INVALID_OPERATION);
    }
    MGL_INFO("MGL DEBUG: Shaders added\n");

    // link
    MGL_INFO("MGL DEBUG: About to link program\n");
    err = glslang_program_link(glsl_program, GLSLANG_MSG_DEFAULT_BIT);
    MGL_INFO("MGL DEBUG: Program link returned %d\n", err);
    if (!err)
    {
        // this is useful.. but information after this failure isn't that interesting
        MGL_ERR("MGL Error: glslang_program_link failed err: %d\n", err);
        MGL_ERR("MGL Error: glslang_program_SPIRV_get_messages:\n%s\n", glslang_program_SPIRV_get_messages(glsl_program));
        MGL_ERR("MGL Error: glslang_program_get_info_log:\n%s\n", glslang_program_get_info_log(glsl_program));
        MGL_ERR("MGL Error: glslang_program_get_info_debug_log:\n%s\n", glslang_program_get_info_debug_log(glsl_program));

        // what glslang found is what the application is told
        if (pptr->log == NULL || pptr->log[0] == 0)
        {
            const char *why = glslang_program_get_info_log(glsl_program);
            size_t len = strlen("link failed:\n") + (why ? strlen(why) : 0) + 1;

            free(pptr->log);
            pptr->log = malloc(len);
            if (pptr->log)
                snprintf(pptr->log, len, "link failed:\n%s", why ? why : "");
        }

        LINK_FAIL(GL_INVALID_OPERATION);
    }

    // hands out the locations auto-map left pending, matching them across stages
    if (!mapProgramIO(glsl_program, glslangStageFor(stage)))
    {
        MGL_ERR("MGL Error: glslang_program_map_io failed\n");
        MGL_ERR("MGL Error: glslang_program_get_info_log:\n%s\n", glslang_program_get_info_log(glsl_program));

        LINK_FAIL(GL_INVALID_OPERATION);
    }

    // The link and mapping still run on a cache hit: they write locations into
    // the shader copies, which reflection and later links read.
    keyed = spirvCacheKey(ctx, pptr, stage, spirv_key);
    hit = keyed && mglShaderCacheGet("spirv", spirv_key, &cached);

    if (hit && !mglShaderCacheVerify())
    {
        uint32_t n = mglBlobGetU32(&cached);
        unsigned int *words = n ? (unsigned int *)malloc(n * sizeof(unsigned int)) : NULL;

        if (words && mglBlobGet(&cached, words, n * sizeof(unsigned int)))
        {
            free(pptr->spirv[stage].ir);
            pptr->spirv[stage].ir = words;
            pptr->spirv[stage].size = n;
            mglBlobFree(&cached);
            goto have_spirv;
        }

        free(words);
        mglBlobFree(&cached);
        hit = false;
    }

    // generate SPIVR
    MGL_INFO("MGL DEBUG: Generating SPIRV for stage %d\n", stage);
    glslang_program_SPIRV_generate(glsl_program, glslangStageFor(stage));
    MGL_INFO("MGL DEBUG: SPIRV generated\n");

    if (glslang_program_SPIRV_get_messages(glsl_program))
    {
        DEBUG_PRINT("%s\n", glslang_program_SPIRV_get_messages(glsl_program));

        LINK_FAIL(GL_INVALID_OPERATION);
    }

    // save SPIRV code
    MGL_INFO("MGL DEBUG: Getting SPIRV size\n");
    pptr->spirv[stage].size = glslang_program_SPIRV_get_size(glsl_program);
    MGL_INFO("MGL DEBUG: SPIRV size: %zu\n", pptr->spirv[stage].size);

    // CRITICAL SECURITY FIX: Prevent integer overflow in SPIRV allocation
    // Check if size * sizeof(unsigned) would overflow size_t
    if (pptr->spirv[stage].size > SIZE_MAX / sizeof(unsigned)) {
        MGL_ERR("MGL SECURITY ERROR: SPIRV size %zu would cause allocation overflow\n", pptr->spirv[stage].size);
        LINK_FAIL(GL_OUT_OF_MEMORY);
    }

    size_t alloc_size = pptr->spirv[stage].size * sizeof(unsigned);
    pptr->spirv[stage].ir = (unsigned int *)malloc(alloc_size);
    if (!pptr->spirv[stage].ir) {
        MGL_ERR("MGL SECURITY ERROR: Failed to allocate %zu bytes for SPIRV\n", alloc_size);
        LINK_FAIL(GL_OUT_OF_MEMORY);
    }
    MGL_INFO("MGL DEBUG: Getting SPIRV IR\n");
    glslang_program_SPIRV_get(glsl_program, pptr->spirv[stage].ir);
    MGL_INFO("MGL DEBUG: SPIRV IR obtained\n");

    if (stage == _FRAGMENT_SHADER && pptr->geom_shader && pptr->geom.writes_primitive_id)
        mglPatchFsPrimitiveId(pptr->spirv[stage].ir, pptr->spirv[stage].size, MGL_GS_PRIMITIVE_ID_LOCATION);

    // Any function the application wrote that touches a uniform hits the same
    // wall as the generated ones: SPIRV-Cross passes the uniform in, and Metal
    // will not take it across address spaces. Folded into main, there is no
    // call to make.
    {
        unsigned int *inlined = NULL;
        size_t n = 0;

        if (mglInlineSpirv(pptr->spirv[stage].ir, pptr->spirv[stage].size, &inlined, &n))
        {
            free(pptr->spirv[stage].ir);
            pptr->spirv[stage].ir = inlined;
            pptr->spirv[stage].size = n;
        }
    }

    if (hit)
    {
        uint32_t n = mglBlobGetU32(&cached);
        size_t bytes = pptr->spirv[stage].size * sizeof(unsigned int);

        if (n != pptr->spirv[stage].size || cached.len - cached.at != bytes ||
            memcmp(cached.data + cached.at, pptr->spirv[stage].ir, bytes))
            MGL_ERR("MGL: shader cache: stage %d of program %u made different SPIR-V\n", stage, pptr->name);
    }
    else if (keyed)
    {
        MglBlob b = { 0 };

        mglBlobPutU32(&b, (uint32_t)pptr->spirv[stage].size);
        mglBlobPut(&b, pptr->spirv[stage].ir, pptr->spirv[stage].size * sizeof(unsigned int));
        mglShaderCachePut("spirv", spirv_key, &b);
        mglBlobFree(&b);
    }

    mglBlobFree(&cached);

have_spirv:
    mglBuildTimeAdd(MGL_BUILD_GLSL_LINK, link_start);

    if (modes_only)
    {
        scanTessExecutionModes(pptr, stage);
        glslang_program_delete(glsl_program);

        return true;
    }

    // compile SPIRV to Metal
    MGL_INFO("MGL DEBUG: About to parse SPIRV to Metal\n");
    pptr->spirv[stage].msl_str = parseSPIRVShaderToMetal(ctx, pptr, stage, NULL, NULL);
    scanMsl(&pptr->spirv[stage]);
    MGL_INFO("MGL DEBUG: SPIRV parsed to Metal\n");

    // the same vertex stage again, still returning its position, for drawing
    // depth and stencil with no fragment shader and the raster on
    // A program that records feedback, or writes buffers or images, keeps the
    // one that returns nothing: its work is those side effects, not pixels.
    if (stage == _VERTEX_SHADER && pptr->spirv[stage].msl_str &&
        pptr->shader_slots[_FRAGMENT_SHADER] == NULL &&
        pptr->shader_slots[_TESS_EVALUATION_SHADER] == NULL &&
        pptr->shader_slots[_GEOMETRY_SHADER] == NULL &&
        pptr->xfb_varying_count == 0 &&
        pptr->spirv_resources_list[stage][SPVC_RESOURCE_TYPE_STORAGE_BUFFER].count == 0 &&
        pptr->spirv_resources_list[stage][SPVC_RESOURCE_TYPE_STORAGE_IMAGE].count == 0 &&
        pptr->spirv_resources_list[stage][SPVC_RESOURCE_TYPE_ATOMIC_COUNTER].count == 0)
    {
        Spirv *v = &pptr->vs_raster;

        free(v->ir);
        free(v->msl_str);
        free(v->entry_point);

        if (v->mtl_function)
            CFRelease(v->mtl_function);

        if (v->mtl_library)
            CFRelease(v->mtl_library);

        memset(v, 0, sizeof(*v));

        v->stage = (GLuint)stage;
        v->size = pptr->spirv[stage].size;
        v->ir = (unsigned int *)malloc(v->size * sizeof(unsigned));

        if (v->ir)
        {
            memcpy(v->ir, pptr->spirv[stage].ir, v->size * sizeof(unsigned));
            pptr->building_vs_raster = GL_TRUE;
            v->msl_str = parseSPIRVShaderToMetal(ctx, pptr, stage, v, NULL);
            scanMsl(v);
            pptr->building_vs_raster = GL_FALSE;
        }
    }
    // ERROR_CHECK_RETURN_VALUE(pptr->spirv[stage].msl_str, GL_INVALID_OPERATION, false);
    if (pptr->spirv[stage].msl_str == NULL) {
        MGL_ERR("MGL Error: parseSPIRVShaderToMetal failed for stage %d\n", stage);
        LINK_FAIL(GL_INVALID_OPERATION);
    }

    // The program owns this now; mglFreeProgram deletes it. Every stage makes
    // one, and each links all the shaders, so the last one made is kept.
    // a stage from the cache has no glslang program
    if (glsl_program)
    {
        if (pptr->linked_glsl_program && pptr->linked_glsl_program != glsl_program)
            glslang_program_delete(pptr->linked_glsl_program);

        pptr->linked_glsl_program = glsl_program;
    }

    pptr->links_made++;
    pptr->executable = GL_TRUE;
    pptr->dirty_bits |= DIRTY_PROGRAM;

    return true;
}

#undef LINK_FAIL

static void freeSyntheticGeometry(Program *pptr)
{
    if (pptr->synthetic_gs)
    {
        free((char *)pptr->synthetic_gs->src);
        free(pptr->synthetic_gs);
        pptr->synthetic_gs = NULL;
    }

    pptr->geom_shader = NULL;
}

typedef void (*MatSetF)(GLMContext, GLuint, GLint, GLsizei, GLboolean, const GLfloat *);
typedef void (*MatSetD)(GLMContext, GLuint, GLint, GLsizei, GLboolean, const GLdouble *);

// Gives one uniform the value its declaration starts it with. The location is
// the struct's own (mglUniformLocationOf); the write goes through the
// glProgramUniform* setters, by pptr->name, for the conversion each type
// needs (matrix columns, doubles, booleans). The name finds pptr while it
// links: a twin links under a hidden name of its own and takes the program's
// only when published (publishRelink), and an in-place link is of the struct
// the name finds.
static void setUniformInitializer(GLMContext ctx, Program *pptr, const MglUniformInit *u)
{
    // [columns - 2][rows - 2]
    static const MatSetF matf[3][3] = {
        { mglProgramUniformMatrix2fv,   mglProgramUniformMatrix2x3fv, mglProgramUniformMatrix2x4fv },
        { mglProgramUniformMatrix3x2fv, mglProgramUniformMatrix3fv,   mglProgramUniformMatrix3x4fv },
        { mglProgramUniformMatrix4x2fv, mglProgramUniformMatrix4x3fv, mglProgramUniformMatrix4fv },
    };
    static const MatSetD matd[3][3] = {
        { mglProgramUniformMatrix2dv,   mglProgramUniformMatrix2x3dv, mglProgramUniformMatrix2x4dv },
        { mglProgramUniformMatrix3x2dv, mglProgramUniformMatrix3dv,   mglProgramUniformMatrix3x4dv },
        { mglProgramUniformMatrix4x2dv, mglProgramUniformMatrix4x3dv, mglProgramUniformMatrix4dv },
    };
    GLint loc = mglUniformLocationOf(pptr, u->name);
    int n = u->rows ? u->cols * u->rows : u->cols;
    GLfloat f[16];
    GLint i[16];
    GLuint ui[16];

    if (loc < 0 || u->cols < 1 || u->cols > 4 || (u->rows && (u->rows < 2 || u->cols < 2)))
        return;

    for (int c = 0; c < n; c++)
    {
        f[c] = (GLfloat)u->values[c];
        i[c] = (GLint)u->values[c];
        ui[c] = (GLuint)u->values[c];
    }

    if (u->rows)
    {
        if (u->kind == 'd')
            matd[u->cols - 2][u->rows - 2](ctx, pptr->name, loc, 1, GL_FALSE, u->values);
        else
            matf[u->cols - 2][u->rows - 2](ctx, pptr->name, loc, 1, GL_FALSE, f);

        return;
    }

    switch (u->kind)
    {
        case 'f':
        {
            static void (*const set[4])(GLMContext, GLuint, GLint, GLsizei, const GLfloat *) = {
                mglProgramUniform1fv, mglProgramUniform2fv, mglProgramUniform3fv, mglProgramUniform4fv };
            set[u->cols - 1](ctx, pptr->name, loc, 1, f);
            break;
        }
        case 'd':
        {
            static void (*const set[4])(GLMContext, GLuint, GLint, GLsizei, const GLdouble *) = {
                mglProgramUniform1dv, mglProgramUniform2dv, mglProgramUniform3dv, mglProgramUniform4dv };
            set[u->cols - 1](ctx, pptr->name, loc, 1, u->values);
            break;
        }
        case 'u':
        {
            static void (*const set[4])(GLMContext, GLuint, GLint, GLsizei, const GLuint *) = {
                mglProgramUniform1uiv, mglProgramUniform2uiv, mglProgramUniform3uiv, mglProgramUniform4uiv };
            set[u->cols - 1](ctx, pptr->name, loc, 1, ui);
            break;
        }
        default:
        {
            static void (*const set[4])(GLMContext, GLuint, GLint, GLsizei, const GLint *) = {
                mglProgramUniform1iv, mglProgramUniform2iv, mglProgramUniform3iv, mglProgramUniform4iv };
            set[u->cols - 1](ctx, pptr->name, loc, 1, i);
            break;
        }
    }
}

// Uniforms declared with a value start with it after every successful link.
// The values a stage's uniforms start with, from the shader cache when it has them.
// They depend on the source and on the version and profile its tree was parsed with.
static int uniformInitializers(GLMContext ctx, Program *pptr, int stage, Shader *sh, MglUniformInit *out, int max)
{
    const char *src = sh->pp_src ? sh->pp_src : sh->src;
    // the tree's text decides its version and profile; on a link from the
    // cache the tree is made only on a miss
    glslang_shader_t *tree = pptr->link_from_cache ? NULL : stageGlsl(pptr, stage, 0);
    const char *text = tree ? glslang_shader_get_preprocessed_code(tree) : mglShaderPreprocessed(sh);
    const void *resource = mglGlslangResource(ctx);
    char key[65];
    MglBlob cached = { 0 };
    MglHash h;
    int n;

    if (!mglShaderCacheOn() || text == NULL)
        return mglUniformInitializers(tree ? tree : stageGlsl(pptr, stage, 0), src, resource, out, max);

    mglHashBegin(&h, "uniform-init");
    mglHashU32(&h, sh->type);
    mglHashStr(&h, src);
    mglHashStr(&h, text);
    mglHashResource(&h, resource);
    mglHashU32(&h, (uint32_t)max);
    mglHashEnd(&h, key);

    if (mglShaderCacheGet("uniform-init", key, &cached) && !mglShaderCacheVerify())
    {
        n = (int)mglBlobGetU32(&cached);

        for (int i = 0; i < n && i < max && !cached.bad; i++)
        {
            char *name = mglBlobGetStr(&cached);

            snprintf(out[i].name, sizeof out[i].name, "%s", name ? name : "");
            free(name);
            out[i].kind = (char)mglBlobGetU32(&cached);
            out[i].cols = (GLint)mglBlobGetU32(&cached);
            out[i].rows = (GLint)mglBlobGetU32(&cached);
            mglBlobGet(&cached, out[i].values, sizeof out[i].values);
        }

        bool ok = !cached.bad && n <= max;

        mglBlobFree(&cached);
        if (ok)
            return n;
    }

    n = mglUniformInitializers(tree ? tree : stageGlsl(pptr, stage, 0), src, resource, out, max);

    MglBlob b = { 0 };

    mglBlobPutU32(&b, (uint32_t)(n > 0 ? n : 0));
    for (int i = 0; i < n; i++)
    {
        mglBlobPutStr(&b, out[i].name);
        mglBlobPutU32(&b, (uint32_t)(unsigned char)out[i].kind);
        mglBlobPutU32(&b, (uint32_t)out[i].cols);
        mglBlobPutU32(&b, (uint32_t)out[i].rows);
        mglBlobPut(&b, out[i].values, sizeof out[i].values);
    }

    if (cached.data)
    {
        if (b.len != cached.len - cached.at || memcmp(b.data, cached.data + cached.at, b.len))
            MGL_ERR("MGL: shader cache: shader %u found other uniform initializers\n", sh->name);
    }
    else
        mglShaderCachePut("uniform-init", key, &b);

    mglBlobFree(&b);
    mglBlobFree(&cached);
    return n;
}

static void applyUniformInitializers(GLMContext ctx, Program *pptr)
{
    MglUniformInit *inits;

    if (pptr->link_status != GL_TRUE)
        return;

    inits = (MglUniformInit *)malloc(256 * sizeof(MglUniformInit));

    if (inits == NULL)
        return;

    for (int s = 0; s < _MAX_SHADER_TYPES; s++)
    {
        Shader *sh = pptr->shader_slots[s];
        int n;

        if (sh == NULL || sh->spirv_binary || (pptr->link_from_cache ? !mglShaderCompiled(sh) : stageGlsl(pptr, s, 0) == NULL))
            continue;

        n = uniformInitializers(ctx, pptr, s, sh, inits, 256);

        for (int k = 0; k < n; k++)
            setUniformInitializer(ctx, pptr, &inits[k]);
    }

    free(inits);
}

// The classic uniform queries list atomic counters after everything else.
static void listAtomicUniforms(Program *pptr)
{
    MglResource *u = pptr->resources.list[MGL_RES_UNIFORM];
    GLint n = 0;

    freeResourceList(&pptr->atomic_uniforms);

    for (GLint i = 0; i < pptr->resources.count[MGL_RES_UNIFORM]; i++)
        n += u[i].type == GL_UNSIGNED_INT_ATOMIC_COUNTER;

    if (n == 0 || (pptr->atomic_uniforms.list = calloc(n, sizeof(SpirvResource))) == NULL)
        return;

    for (GLint i = 0; i < pptr->resources.count[MGL_RES_UNIFORM]; i++)
    {
        if (u[i].type != GL_UNSIGNED_INT_ATOMIC_COUNTER)
            continue;

        SpirvResource *r = &pptr->atomic_uniforms.list[pptr->atomic_uniforms.count++];

        r->name = strdup(u[i].name);
        r->gl_type = GL_UNSIGNED_INT_ATOMIC_COUNTER;
        r->array_size = u[i].array_size > 1 ? u[i].array_size : 1;
        r->location = MGL_NO_LOCATION;
        r->block_index = -1;
        r->offset = u[i].offset;
        r->array_stride = u[i].array_size > 1 ? 4 : 0;
        r->atomic_buffer = u[i].atomic_buffer;
    }
}

// Which elements of the block array whose block type is `name` a stage's
// SPIR-V indexes. Bit k for element k; all bits when an index is not a
// constant. Returns false when the stage has no such array.
static bool blockElementsUsed(const Spirv *sp, const char *name, uint64_t *used)
{
    const uint32_t *w = sp->ir;
    size_t n = sp->size;
    uint32_t type_id = 0, array_id = 0, ptr_id = 0, var_id = 0;

    *used = 0;

    if (w == NULL || n < 5)
        return false;

    // the block's struct type, by name
    for (size_t i = 5; i < n && type_id == 0; i += w[i] >> 16 ? w[i] >> 16 : 1)
        if ((w[i] & 0xFFFF) == 5 && (w[i] >> 16) > 2 && !strcmp((const char *)&w[i + 2], name))
            type_id = w[i + 1];

    for (size_t i = 5; i < n && type_id; i += w[i] >> 16 ? w[i] >> 16 : 1)
    {
        uint32_t op = w[i] & 0xFFFF;

        if (op == 28 && w[i + 2] == type_id)
            array_id = w[i + 1];
        else if (op == 32 && array_id && w[i + 3] == array_id)
            ptr_id = w[i + 1];
        else if (op == 59 && ptr_id && w[i + 1] == ptr_id)
            var_id = w[i + 2];
    }

    if (var_id == 0)
        return false;

    for (size_t i = 5; i < n; i += w[i] >> 16 ? w[i] >> 16 : 1)
    {
        uint32_t op = w[i] & 0xFFFF;

        if ((op != 65 && op != 66) || (w[i] >> 16) < 5 || w[i + 3] != var_id)
            continue;

        uint32_t index = w[i + 4];
        bool constant = false;

        for (size_t j = 5; j < n; j += w[j] >> 16 ? w[j] >> 16 : 1)
            if ((w[j] & 0xFFFF) == 43 && w[j + 2] == index)
            {
                if (w[j + 3] < 64)
                    *used |= 1ull << w[j + 3];
                constant = true;
                break;
            }

        if (!constant)
            *used = ~0ull;
    }

    return true;
}

// glslang marks every element of a block array as used by a stage that uses
// any of them; GL asks which elements that stage actually reads
static void markBlockElementUse(Program *pptr, int kind)
{
    for (GLint b = 0; b < pptr->resources.count[kind]; b++)
    {
        MglResource *r = &pptr->resources.list[kind][b];
        const char *open = r->name ? strrchr(r->name, '[') : NULL;
        char base[128];

        if (open == NULL || open == r->name || (size_t)(open - r->name) >= sizeof base)
            continue;

        int element = atoi(open + 1);

        snprintf(base, sizeof base, "%.*s", (int)(open - r->name), r->name);

        for (int st = 0; st < _MAX_SHADER_TYPES; st++)
        {
            uint64_t used;

            if (!(r->stages & (1u << st)) || !blockElementsUsed(&pptr->spirv[st], base, &used))
                continue;

            if (element >= 64 || !(used & (1ull << element)))
                r->stages &= ~(1u << st);
        }
    }
}

// GL counts only the struct members a shader uses as active uniforms. Each
// member of a plain struct uniform was listed; those glslang's reflection
// does not name are dropped, and so have no location.
static void dropInactiveStructMembers(Program *pptr)
{
    const MglResource *active = pptr->resources.list[MGL_RES_UNIFORM];
    GLint n_active = pptr->resources.count[MGL_RES_UNIFORM];

    if (n_active <= 0)
        return;

    // the lists are compacted, so every index the location table holds moves
    mglForgetUniformSlots(pptr);

    for (int stage = 0; stage < _MAX_SHADER_TYPES; stage++)
    {
        SpirvResourceList *list = &pptr->spirv_resources_list[stage][SPVC_RESOURCE_TYPE_UNIFORM_CONSTANT];
        GLuint kept = 0;

        for (GLuint i = 0; i < list->count; i++)
        {
            SpirvResource *r = &list->list[i];
            bool member = r->name && strchr(r->name, '.') && r->block_index == -1 && r->block_size > 0;
            bool used = !member;

            for (GLint a = 0; !used && a < n_active; a++)
            {
                const char *an = active[a].name;
                size_t len = strlen(r->name);

                // reflection names an array "d[0]"
                used = an && !strncmp(an, r->name, len) && (an[len] == 0 || !strcmp(an + len, "[0]"));
            }

            if (used)
                list->list[kept++] = *r;
            else
                free((void *)r->name);
        }

        list->count = kept;
    }
}

// What the program interface queries answer from, worked out once the link
// has succeeded.
// Whether any stage does image atomics, for the draws that order them
// (programImageAtomics, MGLRenderer.m). Every link path reflects the program
// once every stage has been translated, which is what marks an image as used
// atomically; drawing contexts only read it, so it is never written under
// one of them.
static void noteImageAtomics(Program *pptr)
{
    GLboolean any = GL_FALSE;

    for (int stage = 0; stage < _MAX_SHADER_TYPES && !any; stage++)
    {
        SpirvResourceList *images = &pptr->spirv_resources_list[stage][SPVC_RESOURCE_TYPE_STORAGE_IMAGE];

        for (GLuint i = 0; i < images->count && !any; i++)
            any = images->list[i].atomic;
    }

    pptr->image_atomics = any;
}

static void reflectProgram(GLMContext ctx, Program *pptr)
{
    void *shaders[_MAX_SHADER_TYPES] = { 0 };
    const char *sources[_MAX_SHADER_TYPES] = { 0 };

    noteImageAtomics(pptr);

    mglFreeResourceTable(&pptr->resources);

    if (pptr->link_status != GL_TRUE)
        return;

    MglBlob cached = { 0 };

    if (pptr->link_from_cache && mglShaderCacheGet("reflect", pptr->cache_key, &cached) &&
        getTable(&cached, &pptr->resources))
    {
        // taken from the cache
    }
    else
    {
        if (pptr->link_from_cache)
            MGL_ERR("MGL: shader cache: program %u's reflection could not be read\n", pptr->name);

        for (int s = 0; s < _MAX_SHADER_TYPES; s++)
        {
            Shader *sh = pptr->shader_slots[s];

            if (sh && stageGlsl(pptr, s, 0) && sh->spirv_binary == NULL)
            {
                shaders[s] = stageGlsl(pptr, s, 0);
                sources[s] = sh->pp_src ? sh->pp_src : sh->src;
            }
        }

        mglFreeResourceTable(&pptr->resources);
        mglReflectProgram(shaders, sources, _MAX_SHADER_TYPES, &pptr->resources);

        if (pptr->cache_key[0] && !pptr->link_from_cache)
        {
            MglBlob b = { 0 };

            putTable(&b, &pptr->resources);
            mglShaderCachePut("reflect", pptr->cache_key, &b);
            mglBlobFree(&b);
        }
    }

    mglBlobFree(&cached);
    markBlockElementUse(pptr, MGL_RES_UNIFORM_BLOCK);
    markBlockElementUse(pptr, MGL_RES_STORAGE_BLOCK);
    dropInactiveStructMembers(pptr);
    listAtomicUniforms(pptr);
    applyUniformInitializers(ctx, pptr);
}

static bool xfbSpecial(const char *name, GLint *skip);
static GLint glTypeComponents(GLenum type);

// GL 4.6 section 11.1.2.1: every name given for feedback has to be something
// the last stage before the rasteriser writes, and none may be given twice.
// Only the name before any "." or "[" is looked for, to stay out of the way
// of the members and elements the capture itself still checks.
static const char *xfbVaryingsProblem(GLMContext ctx, Program *p)
{
    GLint total = 0;

    for (GLsizei v = 0; v < p->xfb_varying_count; v++)
    {
        const char *name = p->xfb_varyings[v];
        GLint skip;

        if (name == NULL || xfbSpecial(name, &skip) || !strncmp(name, "gl_", 3))
            continue;

        for (GLsizei w = 0; w < v; w++)
            if (p->xfb_varyings[w] && !strcmp(p->xfb_varyings[w], name))
                return "link failed: a transform feedback varying is named twice";

        size_t base = strcspn(name, ".[");
        MglResource *found = NULL;

        for (GLint r = 0; r < p->resources.count[MGL_RES_CAPTURE_SOURCE] && !found; r++)
        {
            MglResource *cand = &p->resources.list[MGL_RES_CAPTURE_SOURCE][r];

            if (cand->name && !strncmp(cand->name, name, base) &&
                (cand->name[base] == 0 || cand->name[base] == '.' || cand->name[base] == '['))
                found = cand;
        }

        if (!found)
            return "link failed: a transform feedback varying is not written by the stage that records";

        // the whole variable when it is named whole, else one element of it
        GLint comps = glTypeComponents(found->type);

        if (!strcmp(found->name, name) && found->array_size > 1)
            comps *= found->array_size;

        if (p->xfb_buffer_mode == GL_SEPARATE_ATTRIBS &&
            comps > STATE_VAR(max_transform_feedback_separate_components))
            return "link failed: a transform feedback varying has more components than one buffer can take";

        total += comps;
    }

    if (p->xfb_buffer_mode == GL_INTERLEAVED_ATTRIBS &&
        total > STATE_VAR(max_transform_feedback_interleaved_components))
        return "link failed: the transform feedback varyings have more components than can be recorded";

    return NULL;
}

// The vertex stage again, returning nothing, so a draw with the raster off
// can leave it off with a fragment shader in the program. Built on first use.
bool mglBuildNoRasterVertex(GLMContext ctx, Program *pptr)
{
    Spirv *src = &pptr->spirv[_VERTEX_SHADER];
    Spirv *v = &pptr->vs_noraster;

    free(v->msl_str);
    v->msl_str = NULL;

    if (src->ir == NULL || src->size == 0)
        return false;

    free(v->ir);
    free(v->entry_point);
    memset(v, 0, sizeof(*v));

    v->stage = src->stage;
    v->size = src->size;
    v->ir = (unsigned int *)malloc(v->size * sizeof(unsigned));

    if (v->ir == NULL)
        return false;

    memcpy(v->ir, src->ir, v->size * sizeof(unsigned));
    pptr->building_vs_noraster = GL_TRUE;
    v->msl_str = parseSPIRVShaderToMetal(ctx, pptr, _VERTEX_SHADER, v, NULL);
    scanMsl(v);
    pptr->building_vs_noraster = GL_FALSE;

    return v->msl_str != NULL;
}

// One variant built at a time, whichever context's draw asks for it.
static pthread_mutex_t variant_lock = PTHREAD_MUTEX_INITIALIZER;

// The translation of a stage rewrites what the program knows of it: its
// resource lists, its block members, the uniform location table. Another
// context may be drawing with the program, or asking it for a location, at
// that moment, so a variant built after the link translates into a copy that
// reads everything the program has and owns only what the translation
// rewrites; the program itself is never touched.
static Program *scratchProgramFor(const Program *pptr, int stage)
{
    Program *scratch = (Program *)malloc(sizeof(Program));

    if (scratch == NULL)
        return NULL;

    memcpy(scratch, pptr, sizeof(Program));
    memset(scratch->spirv_resources_list[stage], 0, sizeof scratch->spirv_resources_list[stage]);
    memset(&scratch->block_uniforms[stage], 0, sizeof scratch->block_uniforms[stage]);
    scratch->uniform_slots = NULL;
    scratch->uniform_slot_count = 0;
    scratch->uniform_slots_built = GL_FALSE;
    scratch->log = NULL;

    return scratch;
}

static void freeScratchProgram(Program *scratch, int stage)
{
    for (int r = 0; r < MAX_SPVC_RESOURCE_TYPES; r++)
        freeResourceList(&scratch->spirv_resources_list[stage][r]);
    freeResourceList(&scratch->block_uniforms[stage]);
    free(scratch->uniform_slots);
    free(scratch->log);
    free(scratch);
}

// The fragment stage again, run once per sample, for GL_SAMPLE_SHADING.
// Built the first time a draw needs it, by whichever context draws: the
// program stays as the link left it, and the variant appears whole, its MSL
// last.
bool mglBuildSampleRateFragment(GLMContext ctx, Program *pptr)
{
    Spirv *src = &pptr->spirv[_FRAGMENT_SHADER];
    Spirv *v = &pptr->fs_sample_rate;
    Spirv fresh;
    Program *scratch;

    if (__atomic_load_n(&v->msl_str, __ATOMIC_ACQUIRE))
        return true;

    if (src->ir == NULL || src->size == 0)
        return false;

    pthread_mutex_lock(&variant_lock);

    // another context built it while this one waited
    if (v->msl_str)
    {
        pthread_mutex_unlock(&variant_lock);
        return true;
    }

    memset(&fresh, 0, sizeof fresh);
    fresh.stage = src->stage;
    fresh.size = src->size;
    fresh.ir = (unsigned int *)malloc(fresh.size * sizeof(unsigned));
    scratch = fresh.ir ? scratchProgramFor(pptr, _FRAGMENT_SHADER) : NULL;

    if (scratch)
    {
        memcpy(fresh.ir, src->ir, fresh.size * sizeof(unsigned));

        // the shader object may be gone by now, so the name comes from the link
        scratch->building_fs_sample_rate = GL_TRUE;
        fresh.msl_str = parseSPIRVShaderToMetal(ctx, scratch, _FRAGMENT_SHADER, &fresh, src->entry_point);
        scanMsl(&fresh);
        freeScratchProgram(scratch, _FRAGMENT_SHADER);
    }

    if (fresh.msl_str == NULL)
    {
        free(fresh.ir);
        free(fresh.entry_point);
        pthread_mutex_unlock(&variant_lock);
        return false;
    }

    // what an earlier link's variant left behind
    free(v->ir);
    free(v->entry_point);
    if (v->mtl_function)
        CFRelease(v->mtl_function);
    if (v->mtl_library)
        CFRelease(v->mtl_library);

    char *msl = fresh.msl_str;

    fresh.msl_str = NULL;
    *v = fresh;
    __atomic_store_n(&v->msl_str, msl, __ATOMIC_RELEASE);
    pthread_mutex_unlock(&variant_lock);

    return true;
}

// MSL for a draw into both of a window's colour buffers (GL_FRONT_AND_BACK,
// GL_LEFT): Metal sends one fragment output to one attachment, so the variant
// writes its colour 0 to colour 1 as well. Made from the stage's own MSL by
// adding the second output and copying the first into it before every return
// of the entry point. NULL when there is nothing to copy (no colour 0, or a
// second dual-source colour, which goes to attachment 0 only).
static char *bothBuffersMsl(const char *msl, const char *entry)
{
    char head[256], start[512];
    const char *sb, *se, *c0, *ls, *le, *fn;
    char type[128], name[128];
    int used[8] = { 0 };

    snprintf(head, sizeof head, "struct %s_out", entry);
    snprintf(start, sizeof start, "fragment %s_out %s(", entry, entry);

    sb = strstr(msl, head);
    se = sb ? strstr(sb, "};") : NULL;
    fn = strstr(msl, start);
    if (!sb || !se || !fn)
        return NULL;

    for (int k = 0; k < 8; k++)
    {
        char tag[24];
        const char *f;

        snprintf(tag, sizeof tag, "[[color(%d)", k);
        f = strstr(sb, tag);
        used[k] = f && f < se;
    }

    c0 = strstr(sb, "[[color(0)");
    if (!c0 || c0 > se)
        return NULL;

    {
        const char *dual = strstr(sb, "index(1)");

        if (dual && dual < se)
            return NULL;
    }

    // the member's line: "    <type> <name> [[color(0)...]];"
    for (ls = c0; ls > sb && ls[-1] != '\n'; ls--)
        ;
    le = strchr(c0, '\n');
    if (!le)
        return NULL;

    {
        char decl[256];
        size_t n = (size_t)(c0 - ls);
        char *sp;

        if (n >= sizeof decl)
            return NULL;
        memcpy(decl, ls, n);
        decl[n] = 0;
        while (n && decl[n - 1] == ' ')
            decl[--n] = 0;
        sp = strrchr(decl, ' ');
        if (!sp || sp == decl)
            return NULL;
        *sp = 0;
        snprintf(name, sizeof name, "%s", sp + 1);
        {
            char *t = decl;

            while (*t == ' ')
                t++;
            snprintf(type, sizeof type, "%s", t);
        }
        if (!name[0] || !type[0])
            return NULL;
    }

    // a colour 1 of the shader's own has no attachment on the window: it
    // moves to an index nothing uses
    int spare = 0;

    if (used[1])
    {
        for (int k = 2; k < 8 && !spare; k++)
            if (!used[k])
                spare = k;
        if (!spare)
            return NULL;
    }

    size_t len = strlen(msl);
    size_t cap = len * 2 + 1024;
    char *out = malloc(cap), *w = out;
    const char *r = msl;
    char add[512], copy[512];
    int returns = 0;

    if (!out)
        return NULL;

    snprintf(add, sizeof add, "    %s mgl_both_copy [[color(1)]];\n", type);
    snprintf(copy, sizeof copy, "{ out.mgl_both_copy = out.%s; return out; }", name);

    while (*r)
    {
        size_t left = cap - (size_t)(w - out);

        if (left < sizeof copy + sizeof add + 16)
        {
            free(out);
            return NULL;
        }

        if (r == le + 1)
        {
            strcpy(w, add);
            w += strlen(add);
        }

        if (spare && r > sb && r < se && !strncmp(r, "[[color(1)", 10))
        {
            w += sprintf(w, "[[color(%d)", spare);
            r += 10;
            continue;
        }

        if (r >= fn && !strncmp(r, "return out;", 11))
        {
            strcpy(w, copy);
            w += strlen(copy);
            r += 11;
            returns++;
            continue;
        }

        *w++ = *r++;
    }
    *w = 0;

    if (returns == 0)
    {
        free(out);
        return NULL;
    }

    return out;
}

// The fragment stage writing both of a window's colour buffers, built the
// first time a draw under GL_FRONT_AND_BACK or GL_LEFT needs it, by whichever
// context draws. It is the stage's own MSL with one more output, so it reads
// the program's resources exactly as the stage does and the program is never
// touched; it appears whole, its MSL last. False when the stage has no colour
// to copy.
bool mglBuildBothBuffersFragment(GLMContext ctx, Program *pptr)
{
    Spirv *src = &pptr->spirv[_FRAGMENT_SHADER];
    Spirv *v = &pptr->fs_both;
    Spirv fresh;
    char *msl;

    (void)ctx;

    if (__atomic_load_n(&v->msl_str, __ATOMIC_ACQUIRE))
        return true;

    if (src->msl_str == NULL || src->entry_point == NULL)
        return false;

    pthread_mutex_lock(&variant_lock);

    // another context built it while this one waited
    if (v->msl_str)
    {
        pthread_mutex_unlock(&variant_lock);
        return true;
    }

    msl = bothBuffersMsl(src->msl_str, src->entry_point);

    if (msl == NULL)
    {
        pthread_mutex_unlock(&variant_lock);
        return false;
    }

    memset(&fresh, 0, sizeof fresh);
    fresh.stage = src->stage;
    fresh.entry_point = strdup(src->entry_point);
    fresh.msl_flags = src->msl_flags;
    fresh.raster_off = src->raster_off;
    fresh.plain_table = src->plain_table;
    fresh.needs_sizes = src->needs_sizes;

    if (fresh.entry_point == NULL)
    {
        free(msl);
        pthread_mutex_unlock(&variant_lock);
        return false;
    }

    // what an earlier link's variant left behind
    free(v->ir);
    free(v->entry_point);
    if (v->mtl_function)
        CFRelease(v->mtl_function);
    if (v->mtl_library)
        CFRelease(v->mtl_library);

    *v = fresh;
    __atomic_store_n(&v->msl_str, msl, __ATOMIC_RELEASE);
    pthread_mutex_unlock(&variant_lock);

    return true;
}

// The members a stage's "in" or "out" gl_PerVertex redeclaration names, in
// order and space separated. False when the stage does not redeclare it.
static bool perVertexMembers(const char *src, const char *dir, char *out, size_t cap)
{
    const char *p = src;
    size_t dl = strlen(dir);

    if (!src || cap == 0)
        return false;

    while ((p = strstr(p, "gl_PerVertex")) != NULL)
    {
        // look back past spaces for the direction word
        const char *q = p;

        while (q > src && (q[-1] == ' ' || q[-1] == '\t' || q[-1] == '\n' || q[-1] == '\r'))
            q--;

        bool match = (size_t)(q - src) >= dl && !strncmp(q - dl, dir, dl) &&
                     (q - dl == src || !(isalnum((unsigned char)q[-dl - 1]) || q[-dl - 1] == '_'));
        const char *open = p + 12;

        while (*open == ' ' || *open == '\t' || *open == '\n' || *open == '\r')
            open++;

        p += 12;

        if (!match || *open != '{')
            continue;

        const char *close = strchr(open, '}');

        if (!close)
            return false;

        // the last word before each ';' is a member name
        size_t n = 0;
        out[0] = 0;

        for (const char *c = open + 1; c < close; c++)
        {
            if (*c != ';')
                continue;

            const char *e = c;

            while (e > open && !(isalnum((unsigned char)e[-1]) || e[-1] == '_'))
                e--;

            const char *b = e;

            while (b > open && (isalnum((unsigned char)b[-1]) || b[-1] == '_'))
                b--;

            size_t len = (size_t)(e - b);

            if (n + len + 2 >= cap)
                return false;

            memcpy(out + n, b, len);
            n += len;
            out[n++] = ' ';
            out[n] = 0;
        }

        return true;
    }

    return false;
}

static bool linkedFromSpirv(Program *ptr);
static void linkProgram(GLMContext ctx, GLuint program);

static bool programInUse(GLMContext ctx, Program *p);
static void relinkInUse(GLMContext ctx, Program *p);

void mglLinkOwnProgram(GLMContext ctx, GLuint program);

// glLinkProgram. In a share group of two or more contexts every link of an
// application's program is made on a twin (relinkInUse): another context may
// be drawing with the program, or bind it while this links, and a program
// reachable by name is never rebuilt in place under it. A context on its own
// links in place, as before.
void mglLinkProgram(GLMContext ctx, GLuint program)
{
    Program *pptr = findProgram(ctx, program);
    bool company = false;

    if (pptr && ctx->state.share)
    {
        pthread_mutex_t *held = programsLock(ctx);
        company = ctx->state.share->context_count >= 2;
        programsUnlock(held);
    }

    if (!company)
    {
        mglLinkOwnProgram(ctx, program);
        return;
    }

    relinkInUse(ctx, pptr);
}

// The link itself, in place: a context on its own, and the programs MGL makes
// for itself (twins, pipeline programs, fixed-function programs), which no
// other context can find.
void mglLinkOwnProgram(GLMContext ctx, GLuint program)
{
    Program *pptr = findProgram(ctx, program);
    glslang_program_t *old_glsl;
    GLuint old;

    if (pptr == NULL)
    {
        linkProgram(ctx, program);
        return;
    }

    // GL 4.6 13.3.2: not while a feedback object records with it, paused or
    // not, bound or not (mglHoldFeedbackProgram)
    ERROR_CHECK_RETURN(pptr->xfb_users == 0, GL_INVALID_OPERATION);

    // a program in use links on a twin, which keeps its executable if the
    // link fails (GL 4.6 7.3)
    if (pptr->executable && programInUse(ctx, pptr))
    {
        relinkInUse(ctx, pptr);
        return;
    }

    unsigned long long start = mglBuildTimeStart();

    pptr->link_from_cache = linkFromCache(ctx, pptr);

    if (!pptr->link_from_cache)
        copyShadersForLink(ctx, pptr);

    old = pptr->links_made;
    old_glsl = pptr->linked_glsl_program;
    GLuint serial = pptr->link_serial;
    linkProgram(ctx, program);

    // a link that failed after tearing the old executable down leaves
    // nothing to run; only a refusal before that (the program in use) keeps it
    if (pptr->link_status != GL_TRUE && pptr->link_serial != serial)
        pptr->executable = GL_FALSE;

    // the location table for the lists as the link left them
    mglBuildUniformSlots(pptr);

    if (pptr->link_from_cache)
        mglBuildTimeAdd(MGL_BUILD_CACHED_LINK, start);

    pptr->link_from_cache = GL_FALSE;
    pptr->cache_key[0] = 0;

    // whatever stopped a link, its log says it failed
    if (!pptr->link_status && (pptr->log == NULL || pptr->log[0] == 0))
    {
        free(pptr->log);
        pptr->log = strdup("link failed\n");
    }

    if (pptr->links_made != old)
    {
        // a link from the cache leaves the old glslang program, which
        // borrows the copies about to be freed
        if (old_glsl && pptr->linked_glsl_program == old_glsl)
        {
            glslang_program_delete(old_glsl);
            pptr->linked_glsl_program = NULL;
        }

        freeGlslCopies(pptr->kept_glsl);
        memcpy(pptr->kept_glsl, pptr->link_glsl, sizeof(pptr->link_glsl));
        memset(pptr->link_glsl, 0, sizeof(pptr->link_glsl));
    }
    else
        freeGlslCopies(pptr->link_glsl);
}

// Whether p is in use (GL 4.6 7.3): a stage of any program pipeline object,
// bound or not, which BindProgramPipeline can make current again at any time;
// or the current program of some context of the share group.
static bool programInUse(GLMContext ctx, Program *p)
{
    MGLShareGroup *g = ctx->state.share;
    bool used = false;

    if (p->pipeline_refs)
        return true;

    if (g == NULL)
        return ctx->state.program == p;

    pthread_mutex_lock(&g->lock);
    for (GLuint i = 0; i < g->context_count && !used; i++)
    {
        GLMContext c = g->contexts[i];
        ProgramPipeline *pp = c->state.program_pipeline;

        used = c->state.program == p;
        for (int s = 0; pp && !used && s < _MAX_SHADER_TYPES; s++)
            used = pp->stage_programs[s] == p;
    }
    pthread_mutex_unlock(&g->lock);

    return used;
}

// GL 4.6 section 7.3: a program in use that fails to relink keeps drawing with
// the executable it had, and its uniform values. The link rebuilds a program
// in place, so for a program in use, and for every application program once
// the share group has a second context (mglLinkProgram), it is done on a twin
// with the same shaders and link-time settings. A twin that fails leaves the
// program as it was but for its status and log. One that links gives a lone
// context's program its link (adoptLink), so the work is done once; in a
// share group the twin becomes the program instead (publishRelink).
void mglLinkProgram(GLMContext ctx, GLuint program);

// What is the program's own rather than its link's: its name and lifetime,
// what is attached and set for the next link, and what MGL made from it and
// drops when its link serial moves on. The rest is the link, which the two
// exchange.
static void adoptLink(Program *p, Program *twin)
{
    Program old = *p;

    *p = *twin;
    *twin = old;

#define MGL_KEEP(_f_) do { \
        char t_[sizeof(p->_f_)]; \
        memcpy(t_, &p->_f_, sizeof(t_)); \
        memcpy(&p->_f_, &twin->_f_, sizeof(t_)); \
        memcpy(&twin->_f_, t_, sizeof(t_)); \
    } while (0)
    MGL_KEEP(name);
    MGL_KEEP(refcount);
    MGL_KEEP(delete_status);
    MGL_KEEP(shader_slots);
    MGL_KEEP(also_attached);
    MGL_KEEP(pipeline_refs);
    MGL_KEEP(separable);
    MGL_KEEP(binary_retrievable_hint);
    MGL_KEEP(xfb_varyings);
    MGL_KEEP(xfb_varying_count);
    MGL_KEEP(xfb_buffer_mode);
    MGL_KEEP(attrib_binds);
    MGL_KEEP(frag_binds);
    MGL_KEEP(attrib_bind_count);
    MGL_KEEP(frag_bind_count);
    // each context's twins stay with the program; their serials no longer
    // match the link it now has, so the next draw makes them again
    MGL_KEEP(twins);
    MGL_KEEP(wide_line_gs);
#undef MGL_KEEP
}

static void relinkInUseLocked(GLMContext ctx, Program *p);

// A program in use in a share group of two or more contexts, linked again:
// the twin that linked becomes the program, and p, which the other contexts
// may be drawing with on other threads, is never written. GL 4.6 5.3.3 rule 1
// gives this context the new executable at once, and rule 3 lets the others
// draw with the old one until they bind the program again (rule 4), flush or
// swap (mglFollowRelinks), which then frees p if nothing else holds it.
//
// What moves and what stays is marked field by field in the Program struct
// (@program, @link, @struct). The twin was made with every @program field
// (relinkInUseLocked: the shaders with references of their own, the feedback
// varyings, the attribute and fragment-data bindings, separable, the binary
// hint and the wide-line stage), and its link set link_status,
// validate_status and log; here it takes the name, so the object label too,
// and the deletion flag. p keeps everything of its link, its
// per-context twins (made from that link) and its own shader references,
// which its lazily made variants still read (spirvToMetal). It holds a
// reference on the twin (successor) until it goes.
//
// Under the share group's lock, which relinkInUse holds.
static void publishRelink(GLMContext ctx, Program *p, Program *twin)
{
    GLuint name = p->name;
    bool changed;

    // p stays whole until this is done, whatever lets go of it on the way
    p->refcount++;

    // the twin's borrowed name goes back, and it takes the program's
    mglHideProgram(ctx, twin);
    removeHashElement(&SHARED(program_table), name);
    twin->name = name;
    twin->delete_status = p->delete_status;
    insertHashElement(&SHARED(program_table), name, twin);

    // the program object stays in use while p is (GL 4.6 5.1.3)
    p->successor = twin;
    twin->refcount++;

    // The structs p replaced need only the newest, which carries the name,
    // not each its own successor: they move their reference to the twin, so
    // a struct in between goes as soon as no context draws with it. A context
    // that never flushes or binds again keeps two structs alive however often
    // another relinks, not one per relink.
    for (Program *q = p->replaced; q; q = q->replaced_next)
    {
        twin->refcount++;
        q->successor = twin;
        p->refcount--;
    }
    p->replaced_next = p->replaced;
    p->replaced = NULL;
    twin->replaced = p;

    // this context's own references move to the new executable (rule 1)
    if (ctx->state.program == p)
    {
        twin->refcount++;
        p->refcount--;
        ctx->state.program = twin;
        ctx->state.dirty_bits |= DIRTY_PROGRAM;
    }

    for (size_t k = 0; k < STATE(program_pipeline_table).size; k++)
    {
        ProgramPipeline *pp = (ProgramPipeline *)STATE(program_pipeline_table).keys[k].data;

        if (pp == NULL)
            continue;

        changed = false;
        for (int s = 0; s < _MAX_SHADER_TYPES; s++)
            if (pp->stage_programs[s] == p)
            {
                setPipelineStage(ctx, pp, s, twin->stage_src[s] ? twin : NULL);
                changed = true;
            }

        if (pp->active == p)
            setPipelineActive(ctx, pp, twin);

        if (changed)
        {
            mglDropPipelineProgram(ctx, pp);
            pp->validated = GL_FALSE;
            STATE(dirty_bits) |= DIRTY_PROGRAM;
        }
    }

    // p is no GL object's any more: it goes when the last context drawing
    // with it lets go (freeDeletedProgram leaves the name, now the twin's)
    p->delete_status = GL_TRUE;
    __atomic_store_n(&p->superseded, true, __ATOMIC_RELAXED);

    if (--p->refcount == 0)
        mglFreeProgram(ctx, p);

}

// The copy is MGL's own: the share group's lock is held from its name's first
// use to its last, so no other context sees the name, and once linked it
// leaves the tables (mglHideProgram) and is freed directly, or takes the
// program's name (publishRelink).
static void relinkInUse(GLMContext ctx, Program *p)
{
    MGLShareGroup *g = ctx->state.share;
    bool recording;

    if (g)
        pthread_mutex_lock(&g->lock);
    // a feedback object recording with it, in any context (13.3.2), holds it
    // under this lock (mglHoldFeedbackProgram)
    recording = p->xfb_users > 0;
    if (!recording)
        relinkInUseLocked(ctx, p);
    if (g)
        pthread_mutex_unlock(&g->lock);

    ERROR_CHECK_RETURN(!recording, GL_INVALID_OPERATION);
}

static void relinkInUseLocked(GLMContext ctx, Program *p)
{
    GLuint name = mglCreateProgram(ctx);
    Program *twin = findProgram(ctx, name);

    if (twin == NULL)
    {
        p->link_status = GL_FALSE;
        p->validate_status = GL_FALSE;
        free(p->log);
        p->log = strdup("link failed: out of memory");
        return;
    }

    for (int s = 0; s < _MAX_SHADER_TYPES; s++)
    {
        twin->shader_slots[s] = p->shader_slots[s];
        if (p->shader_slots[s])
            p->shader_slots[s]->refcount++;

        for (int k = 0; k < MGL_STAGE_EXTRA_UNITS; k++)
        {
            twin->also_attached[s][k] = p->also_attached[s][k];
            if (p->also_attached[s][k])
                p->also_attached[s][k]->refcount++;
        }
    }

    twin->separable = p->separable;
    twin->binary_retrievable_hint = p->binary_retrievable_hint;
    // a wide-line copy links with its generated geometry stage (wide_lines.c)
    if (p->wide_line_gs)
        twin->wide_line_gs = strdup(p->wide_line_gs);

    ctx->error_suppress++;
    if (p->xfb_varying_count > 0)
        mglTransformFeedbackVaryings(ctx, name, p->xfb_varying_count, (const GLchar *const *)p->xfb_varyings,
                                     p->xfb_buffer_mode);
    for (GLint i = 0; i < p->attrib_bind_count; i++)
        if (p->attrib_binds[i].name)
            mglBindAttribLocation(ctx, name, p->attrib_binds[i].location, p->attrib_binds[i].name);
    for (GLint i = 0; i < p->frag_bind_count; i++)
        if (p->frag_binds[i].name)
            mglBindFragDataLocationIndexed(ctx, name, p->frag_binds[i].location, p->frag_binds[i].index,
                                           p->frag_binds[i].name);

    mglLinkOwnProgram(ctx, name);
    ctx->error_suppress--;

    // In a share group the twin takes the program's place, and the struct
    // other contexts may draw with is left as it is. A failed link too, when
    // nothing uses the program: "If LinkProgram failed, any information about
    // a previous link of that program object is lost" (GL 4.6 7.3), while a
    // program in use keeps its executable (below).
    if (ctx->state.share && ctx->state.share->context_count >= 2 &&
        (twin->link_status == GL_TRUE || !programInUse(ctx, p)))
    {
        publishRelink(ctx, p, twin);
        return;
    }

    if (twin->link_status == GL_TRUE)
        adoptLink(p, twin);
    else
    {
        p->link_status = GL_FALSE;
        p->validate_status = GL_FALSE;
        free(p->log);
        p->log = twin->log ? strdup(twin->log) : strdup("link failed");
    }

    // the twin goes, with the old executable when the program took the new one
    mglHideProgram(ctx, twin);
    mglFreeProgram(ctx, twin);
}

// Why glslang will not link the program's own shaders together, or NULL if
// it will. Only asked after a link has already failed, for its log.
static char *glslangLinkProblem(GLMContext ctx, Program *pptr)
{
    glslang_program_t *trial = glslang_program_create();
    char *why = NULL;

    if (trial && addShadersToProgram(ctx, pptr, trial) && !glslang_program_link(trial, GLSLANG_MSG_DEFAULT_BIT))
    {
        const char *log = glslang_program_get_info_log(trial);

        if (log && log[0])
        {
            size_t len = strlen("link failed:\n") + strlen(log) + 1;

            why = malloc(len);
            if (why)
                snprintf(why, len, "link failed:\n%s", log);
        }
    }

    if (trial)
        glslang_program_delete(trial);

    return why;
}

static void linkProgram(GLMContext ctx, GLuint program)
{
    Program *pptr;

    pptr = findProgram(ctx, program);

    ERROR_CHECK_RETURN(pptr, mglProgramNameError(ctx, program));

    // the program feedback is recording with cannot be relinked under it
    ERROR_CHECK_RETURN(!(pptr == ctx->state.program && ctx->state.transform_feedback &&
                         ctx->state.transform_feedback->active), GL_INVALID_OPERATION);

    if (pptr->log)
    {
        free(pptr->log);
        pptr->log = NULL;
    }

    // a failed relink keeps the executable the program already has, so a
    // link glslang will refuse is caught before anything is torn down
    if (pptr->executable && !linkedFromSpirv(pptr))
    {
        glslang_program_t *trial = glslang_program_create();
        bool ok = trial && addShadersToProgram(ctx, pptr, trial) &&
                  glslang_program_link(trial, GLSLANG_MSG_DEFAULT_BIT);

        if (!ok)
        {
            pptr->link_status = GL_FALSE;
            pptr->validate_status = GL_FALSE;
            pptr->log = strdup(trial && glslang_program_get_info_log(trial) ?
                               glslang_program_get_info_log(trial) : "link failed");
        }

        if (trial)
            glslang_program_delete(trial);

        if (!ok)
            return;
    }

    pptr->link_status = GL_TRUE;
    pptr->tess_geom_mismatch = GL_FALSE;
    pptr->validate_status = GL_FALSE;
    mglFreeResourceTable(&pptr->resources);

    // GL 4.6 7.3: the new executable is made of the shaders attached now. The
    // stages linked below replace what they had; a stage with no shader now
    // (detached since the last link) must not keep its old uniforms, outputs,
    // subroutines or Metal function.
    for (int s = 0; s < _MAX_SHADER_TYPES; s++)
        if (pptr->shader_slots[s] == NULL)
            freeStageLink(pptr, s);

    // the new executable's uniforms start from their initialisers or zero
    mglResetProgramUniforms(ctx, pptr);

    // every link gets a number no other link has had, even with two
    // contexts linking at once
    static GLuint serial;
    pptr->link_serial = __atomic_add_fetch(&serial, 1, __ATOMIC_RELAXED);
    pptr->maps_serial = mglNextMapsSerial();
    // a program in use maps its buffers again for the new link at the next
    // draw; an ended render pass no longer forces that remap
    ctx->state.dirty_bits |= DIRTY_PROGRAM;
    pptr->uses_draw_id = -1;
    pptr->uses_point_coord = -1;
    // a new link means a new fragment stage to run per sample
    free(pptr->fs_sample_rate.msl_str);
    pptr->fs_sample_rate.msl_str = NULL;
    // and a new one writing both window buffers
    free(pptr->fs_both.msl_str);
    pptr->fs_both.msl_str = NULL;
    pptr->linked_separable = pptr->separable;

    for (int s = 0; s < _MAX_SHADER_TYPES; s++)
    {
        free(pptr->stage_src[s]);
        pptr->stage_src[s] = NULL;

        free(pptr->stage_pp_src[s]);
        pptr->stage_pp_src[s] = pptr->shader_slots[s] && pptr->shader_slots[s]->pp_src
                                ? strdup(pptr->shader_slots[s]->pp_src) : NULL;

        // what was compiled, which is what links
        if (pptr->shader_slots[s] && pptr->shader_slots[s]->src)
            pptr->stage_src[s] = strdup(pptr->shader_slots[s]->compiled_src ? pptr->shader_slots[s]->compiled_src
                                                                             : pptr->shader_slots[s]->src);

        for (int k = 0; k < MGL_STAGE_EXTRA_UNITS; k++)
        {
            Shader *unit = pptr->also_attached[s][k];

            free(pptr->unit_src[s][k]);
            pptr->unit_src[s][k] = unit && unit->src ? strdup(unit->compiled_src ? unit->compiled_src : unit->src)
                                                     : NULL;
        }
    }

    // and the varyings it records, which glTransformFeedbackVaryings changes
    // only for the next link
    for (GLsizei i = 0; i < pptr->linked_xfb_count; i++)
        free(pptr->linked_xfb_varyings[i]);
    free(pptr->linked_xfb_varyings);
    pptr->linked_xfb_varyings = NULL;
    pptr->linked_xfb_count = 0;
    pptr->linked_xfb_mode = pptr->xfb_buffer_mode;

    if (pptr->xfb_varying_count > 0 &&
        (pptr->linked_xfb_varyings = calloc((size_t)pptr->xfb_varying_count, sizeof(char *))) != NULL)
    {
        pptr->linked_xfb_count = pptr->xfb_varying_count;
        for (GLsizei i = 0; i < pptr->xfb_varying_count; i++)
            pptr->linked_xfb_varyings[i] = pptr->xfb_varyings[i] ? strdup(pptr->xfb_varyings[i]) : NULL;
    }

    // a compute shader shares its program with no other stage
    if (pptr->shader_slots[_COMPUTE_SHADER])
    {
        for (int s = 0; s < _MAX_SHADER_TYPES; s++)
        {
            if (s != _COMPUTE_SHADER && pptr->shader_slots[s])
            {
                pptr->link_status = GL_FALSE;
                pptr->validate_status = GL_FALSE;
                free(pptr->log);
                pptr->log = strdup("link failed: a compute shader cannot be linked with other stages");

                return;
            }
        }

        // some unit of the stage has to give the work group size
        bool sized = false;

        for (int k = -1; k < MGL_STAGE_EXTRA_UNITS && !sized; k++)
        {
            Shader *sh = k < 0 ? pptr->shader_slots[_COMPUTE_SHADER] : pptr->also_attached[_COMPUTE_SHADER][k];
            const char *src = sh ? (sh->pp_src ? sh->pp_src : sh->src) : NULL;

            sized = sh && (sh->spirv_binary || (src && strstr(src, "local_size_")));
        }

        if (!sized)
        {
            pptr->link_status = GL_FALSE;
            pptr->validate_status = GL_FALSE;
            free(pptr->log);
            pptr->log = strdup("link failed: no compute shader gives a work group size");

            return;
        }
    }

    // GL_EXT_mesh_shader: the mesh pipeline stands in for the vertex one
    if (pptr->shader_slots[_MESH_SHADER] || pptr->shader_slots[_TASK_SHADER])
    {
        const char *why = NULL;

        if (pptr->shader_slots[_VERTEX_SHADER] || pptr->shader_slots[_TESS_CONTROL_SHADER] ||
            pptr->shader_slots[_TESS_EVALUATION_SHADER] || pptr->shader_slots[_GEOMETRY_SHADER])
            why = "link failed: a mesh or task shader cannot be linked with vertex, tessellation or geometry shaders";
        else if (!pptr->shader_slots[_MESH_SHADER] && !pptr->separable)
            why = "link failed: a task shader needs a mesh shader";
        else if (pptr->xfb_varying_count > 0)
            why = "link failed: a mesh program has no transform feedback";

        if (why)
        {
            pptr->link_status = GL_FALSE;
            pptr->validate_status = GL_FALSE;
            free(pptr->log);
            pptr->log = strdup(why);

            return;
        }
    }

    // GL 4.6 section 7.3: the shaders of one program are all SPIR-V or none are
    {
        int spirv = 0, glsl = 0;

        for (int st = 0; st < _MAX_SHADER_TYPES; st++)
            for (int k = 0; k <= MGL_STAGE_EXTRA_UNITS; k++)
            {
                Shader *sh = k ? pptr->also_attached[st][k - 1] : pptr->shader_slots[st];

                if (sh && sh->spirv_binary)
                    spirv++;
                else if (sh)
                    glsl++;
            }

        if (spirv && glsl)
        {
            pptr->link_status = GL_FALSE;
            pptr->validate_status = GL_FALSE;
            free(pptr->log);
            pptr->log = strdup("link failed: SPIR-V and GLSL shaders cannot be linked together");

            return;
        }
    }

    // GLSL 4.60 section 7.1: a gl_PerVertex redeclared in two stages of one
    // program has to name the same members in both
    {
        static const int order[] = { _VERTEX_SHADER, _TESS_CONTROL_SHADER, _TESS_EVALUATION_SHADER,
                                     _GEOMETRY_SHADER };
        int prev = -1;

        for (int i = 0; i < 4; i++)
        {
            int st = order[i];

            if (!pptr->shader_slots[st])
                continue;

            if (prev >= 0)
            {
                Shader *a = pptr->shader_slots[prev], *b = pptr->shader_slots[st];
                char out_m[512], in_m[512];

                if (perVertexMembers(a->pp_src ? a->pp_src : a->src, "out", out_m, sizeof out_m) &&
                    perVertexMembers(b->pp_src ? b->pp_src : b->src, "in", in_m, sizeof in_m) &&
                    strcmp(out_m, in_m) != 0)
                {
                    pptr->link_status = GL_FALSE;
                    pptr->validate_status = GL_FALSE;
                    free(pptr->log);
                    pptr->log = strdup("link failed: two stages redeclare gl_PerVertex with different members");

                    return;
                }
            }

            prev = st;
        }
    }

    // varyings to record need a stage that writes vertices to record; a
    // separable control shader has none and simply records nothing
    if (pptr->xfb_varying_count > 0 && !pptr->shader_slots[_VERTEX_SHADER] &&
        !pptr->shader_slots[_TESS_EVALUATION_SHADER] && !pptr->shader_slots[_GEOMETRY_SHADER] &&
        !pptr->separable)
    {
        pptr->link_status = GL_FALSE;
        pptr->validate_status = GL_FALSE;
        free(pptr->log);
        pptr->log = strdup("link failed: transform feedback varyings were given, but no vertex, "
                           "tessellation evaluation or geometry shader writes them");

        return;
    }

    // GL 4.6 section 7.3: a program with one tessellation stage and not the
    // other does not link. Both together are the tessellation pipeline.
    memset(&pptr->tess, 0, sizeof(pptr->tess));

    if (pptr->shader_slots[_TESS_CONTROL_SHADER] || pptr->shader_slots[_TESS_EVALUATION_SHADER])
    {
        // An evaluation shader on its own is legal -- the control stage is
        // then fixed function, passing the patch through with the levels set
        // by glPatchParameterfv. A control shader without one is not, unless
        // the program is separable, which is allowed to hold a single stage.
        if (pptr->shader_slots[_TESS_EVALUATION_SHADER] == NULL && !pptr->separable)
        {
            pptr->link_status = GL_FALSE;
            pptr->validate_status = GL_FALSE;
            free(pptr->log);
            pptr->log = strdup("link failed: a tessellation control shader needs an "
                               "evaluation shader to go with it");

            return;
        }

        pptr->tess.active = pptr->shader_slots[_TESS_EVALUATION_SHADER] != NULL;
        pptr->tess.has_control = pptr->shader_slots[_TESS_CONTROL_SHADER] != NULL;

        if (pptr->tess.active)
        {
            Shader *tes = pptr->shader_slots[_TESS_EVALUATION_SHADER];
            const char *tsrc = tes->pp_src ? tes->pp_src : tes->src;
            int domain = -1, spacing = 0;
            bool cw = false, points = false;

            if (tsrc)
                mglTesLayout(tsrc, &domain, &spacing, &cw, &points);

            pptr->tess.gl_domain = domain;
            pptr->tess.gl_spacing = spacing;
            pptr->tess.gl_cw = cw;
            pptr->tess.gl_points = points;
        }
        pptr->tess.lower_left = (ctx->state.var.clip_origin == GL_LOWER_LEFT);

        // a separable control shader has no evaluation stage here to take the
        // domain from, so its own declaration is all there is
        if (!pptr->tess.active && pptr->tess.has_control)
            linkAndCompileProgramToMetal(ctx, pptr, _TESS_CONTROL_SHADER, true);
    }

    int stages_linked = 0;

    // GL 4.6 section 7.3: glLinkProgram raises an error only for a bad program
    // object. A stage that will not build sets LINK_STATUS false instead.
    ctx->error_suppress++;

    // the subroutines the rewrite found belong to the program from here on.
    // This sits ahead of everything else because a geometry or separable
    // program leaves by its own door further down and would never reach it.
    for (int stage = _VERTEX_SHADER; stage < _MAX_SHADER_TYPES; stage++)
        if (pptr->shader_slots[stage])
            mglCopySubroutineInfo(&pptr->subroutines[stage], &pptr->shader_slots[stage]->subroutines);

    // Point-mode isolines on their own get a geometry stage that passes each
    // point through, since Metal cannot draw isolines at all.
    freeSyntheticGeometry(pptr);
    pptr->geom_shader = pptr->shader_slots[_GEOMETRY_SHADER];

    if (pptr->geom_shader == NULL && pptr->tess.active)
    {
        Shader *tes = pptr->shader_slots[_TESS_EVALUATION_SHADER];
        const char *tsrc = tes->pp_src ? tes->pp_src : tes->src;

        int kind = 0, input = 0;

        // Metal cannot tessellate isolines at all, and has no point mode.
        // Those, and triangles and quads when something has to see the
        // primitives one by one for transform feedback or cull distance, are
        // cut up on the CPU and drawn through a geometry stage that passes
        // them straight on.
        if (tsrc)
        {
            int domain, spacing;
            bool cw, points;

            mglTesLayout(tsrc, &domain, &spacing, &cw, &points);

            if (domain == 2 || points ||
                ((domain == 0 || domain == 1) && (pptr->xfb_varying_count > 0 || strstr(tsrc, "xfb_") ||
                                                  strstr(tsrc, "gl_CullDistance"))))
            {
                kind = 1;
                input = points ? 0 : domain == 2 ? 1 : 2;
            }
        }

        if (kind)
        {
            Shader *fake = (Shader *)calloc(1, sizeof(Shader));
            char *gsrc = mglPassThroughGeometry(tsrc, input);

            if (fake && gsrc)
            {
                fake->name = tes->name;
                fake->type = GL_GEOMETRY_SHADER;
                fake->src = gsrc;
                pptr->synthetic_gs = fake;
                pptr->geom_shader = fake;
            }
            else
            {
                free(fake);
                free(gsrc);
            }
        }
    }

    // the copy of a program wide lines are drawn with (wide_lines.c)
    if (pptr->geom_shader == NULL && pptr->wide_line_gs)
    {
        Shader *fake = (Shader *)calloc(1, sizeof(Shader));
        char *gsrc = strdup(pptr->wide_line_gs);

        if (fake && gsrc)
        {
            fake->name = pptr->shader_slots[_VERTEX_SHADER] ? pptr->shader_slots[_VERTEX_SHADER]->name : 0;
            fake->type = GL_GEOMETRY_SHADER;
            fake->src = gsrc;
            pptr->synthetic_gs = fake;
            pptr->geom_shader = fake;
        }
        else
        {
            free(fake);
            free(gsrc);
        }
    }

    // A separable program with a geometry stage but no vertex stage gets that
    // from another program in a pipeline, so there is nothing to build for it
    // on its own; the pipeline links the stages together when it draws.
    if (pptr->geom_shader && pptr->separable && pptr->shader_slots[_VERTEX_SHADER] == NULL)
    {
        // the strides its xfb qualifiers give are still the program's to report
        noteShaderCapture(pptr);
        assignUniformLocations(pptr);
        // it has no driver uniforms of its own; the last link's ids must not
        // outlive it (mglAssignDriverStorage is not reached from here)
        free(pptr->driver_ids);
        pptr->driver_ids = NULL;
        pptr->executable = pptr->executable || pptr->link_status == GL_TRUE;
        pptr->validate_status = pptr->link_status;
        reflectProgram(ctx, pptr);

        if (pptr->link_status == GL_TRUE)
            mglResetSubroutines(ctx, pptr);

        ctx->error_suppress--;

        return;
    }

    // A geometry shader never reaches Metal as one; it is rewritten into a
    // compute pass with a generated vertex shader in front of the raster.
    if (pptr->geom_shader)
    {
        if (linkGeometryProgram(ctx, pptr) == false)
        {
            pptr->link_status = GL_FALSE;
            pptr->validate_status = GL_FALSE;

            // the stages may simply not match, which glslang can say
            if (pptr->log == NULL)
                pptr->log = glslangLinkProblem(ctx, pptr);

            if (pptr->log == NULL)
                pptr->log = strdup("link failed: the geometry shader could not be rewritten");

            ctx->error_suppress--;

            return;
        }

        // the fragment stage is the only one left that still builds normally
        if (pptr->shader_slots[_FRAGMENT_SHADER] &&
            linkAndCompileProgramToMetal(ctx, pptr, _FRAGMENT_SHADER, false) == false)
            pptr->link_status = GL_FALSE;

        assignUniformLocations(pptr);

        if (uniformLocationProblem(pptr))
        {
            pptr->link_status = GL_FALSE;

            if (pptr->log == NULL)
                pptr->log = strdup(uniformLocationProblem(pptr));
        }

        if (imageUniformProblem(ctx, pptr))
        {
            pptr->link_status = GL_FALSE;

            if (pptr->log == NULL)
                pptr->log = strdup(imageUniformProblem(ctx, pptr));
        }

        if (limitProblem(ctx, pptr))
        {
            pptr->link_status = GL_FALSE;

            if (pptr->log == NULL)
                pptr->log = strdup(limitProblem(ctx, pptr));
        }
        pptr->num_samples_loc = mglFindNumSamplesLocation(pptr);
        pptr->indexed_draw_loc = mglFindUniformByName(pptr, MGL_INDEXED_DRAW_NAME);
        pptr->nv_first_loc[0] = mglFindUniformByName(pptr, MGL_NV_TASK_FIRST_NAME);
        pptr->nv_first_loc[1] = mglFindUniformByName(pptr, MGL_NV_MESH_FIRST_NAME);
        pptr->sample_mask_off_loc = mglFindSampleMaskOffLocation(pptr);
        pptr->depth_range_loc = mglFindUniformByName(pptr, MGL_DEPTH_RANGE_NAME);
        mglBuildOpaqueViews(pptr);
#ifdef MGL_COMPAT_PROFILE
        mglFindAlphaTestLocations(pptr);
#endif
#ifdef MGL_COMPAT_CONTEXTS
        mglCompatForgetBuiltins(pptr);
#endif
        pptr->tess.patches_loc = mglFindUniformByName(pptr, "mglPatchesU");

        pptr->geom.prims_loc   = mglFindUniformByName(pptr, "mglGsPrimsU");
        pptr->geom.indexed_loc = mglFindUniformByName(pptr, "mglGsIndexedU");
        pptr->geom.first_loc   = mglFindUniformByName(pptr, "mglGsFirstU");
        pptr->geom.stride_loc  = mglFindUniformByName(pptr, "mglGsStrideU");
        pptr->geom.per_instance_loc = mglFindUniformByName(pptr, "mglGsPerInstanceU");

        // the uniforms the driver writes per draw live in each drawing context
        mglAssignDriverStorage(pptr);

        if (pptr->link_status == GL_TRUE)
        {
            pptr->dirty_bits |= DIRTY_PROGRAM;

            if (ctx->mtl_funcs.mtlBindProgram(ctx, pptr) == false)
            {
                pptr->link_status = GL_FALSE;

                if (pptr->log == NULL)
                    pptr->log = strdup("link failed: Metal rejected the generated MSL");
            }
        }

        if (pptr->link_status == GL_TRUE)
            pptr->executable = GL_TRUE;

        pptr->validate_status = pptr->link_status;
        reflectProgram(ctx, pptr);

        if (pptr->link_status == GL_TRUE)
            mglResetSubroutines(ctx, pptr);
        ctx->error_suppress--;

        return;
    }

    if (pptr->tess.active)
    {
        if (pptr->tess.has_control)
            linkAndCompileProgramToMetal(ctx, pptr, _TESS_CONTROL_SHADER, true);
        else
            // no control shader: the patch reaches the evaluation stage exactly
            // as the application laid it out
            pptr->tess.out_control_points = (GLuint)ctx->state.var.patch_vertices;

        linkAndCompileProgramToMetal(ctx, pptr, _TESS_EVALUATION_SHADER, true);

        // Metal cannot tessellate isolines at all. Refusing the link says so
        // where the application can see it.
        if (pptr->tess.patch_kind == SpvExecutionModeIsolines)
        {
            pptr->link_status = GL_FALSE;
            pptr->validate_status = GL_FALSE;
            free(pptr->log);
            pptr->log = strdup("link failed: Metal has no isoline tessellation");
            ctx->error_suppress--;

            return;
        }
    }

    for (int stage=0; stage<_MAX_SHADER_TYPES; stage++)
    {
        free(pptr->spirv[stage].msl_str);
        pptr->spirv[stage].msl_str = NULL;

        if (pptr->shader_slots[stage] == NULL)
            continue;

        if (linkStageToMetal(ctx, pptr, stage) == false)
            pptr->link_status = GL_FALSE;
        else
            stages_linked++;
    }

    // a program with no stage, or one whose stage failed, did not link
    if (stages_linked == 0)
        pptr->link_status = GL_FALSE;

    scanMeshModes(pptr);

    linkTransformCapture(ctx, pptr);

    if (pptr->link_status == GL_TRUE)
        linkCullProgram(pptr);

    // made here, from the stage as recording left it, and not at draw time:
    // building it again rereads the stage's resources
    if (pptr->link_status == GL_TRUE && pptr->shader_slots[_FRAGMENT_SHADER] &&
        pptr->shader_slots[_VERTEX_SHADER] && !pptr->tess.active && !pptr->geom_shader)
        mglBuildNoRasterVertex(ctx, pptr);

    assignUniformLocations(pptr);

    if (pptr->link_status == GL_TRUE && uniformLocationProblem(pptr))
    {
        pptr->link_status = GL_FALSE;
        free(pptr->log);
        pptr->log = strdup(uniformLocationProblem(pptr));
    }

    if (pptr->link_status == GL_TRUE && imageUniformProblem(ctx, pptr))
    {
        pptr->link_status = GL_FALSE;
        free(pptr->log);
        pptr->log = strdup(imageUniformProblem(ctx, pptr));
    }

    if (pptr->link_status == GL_TRUE && limitProblem(ctx, pptr))
    {
        pptr->link_status = GL_FALSE;
        free(pptr->log);
        pptr->log = strdup(limitProblem(ctx, pptr));
    }

    resolveTransformCaptureUniforms(pptr);

    pptr->num_samples_loc = mglFindNumSamplesLocation(pptr);
    pptr->indexed_draw_loc = mglFindUniformByName(pptr, MGL_INDEXED_DRAW_NAME);
    pptr->nv_first_loc[0] = mglFindUniformByName(pptr, MGL_NV_TASK_FIRST_NAME);
    pptr->nv_first_loc[1] = mglFindUniformByName(pptr, MGL_NV_MESH_FIRST_NAME);
    pptr->sample_mask_off_loc = mglFindSampleMaskOffLocation(pptr);
    pptr->depth_range_loc = mglFindUniformByName(pptr, MGL_DEPTH_RANGE_NAME);
    mglBuildOpaqueViews(pptr);
#ifdef MGL_COMPAT_PROFILE
    mglFindAlphaTestLocations(pptr);
#endif
#ifdef MGL_COMPAT_CONTEXTS
    mglCompatForgetBuiltins(pptr);
#endif
    pptr->tess.patches_loc = mglFindUniformByName(pptr, "mglPatchesU");

    // the uniforms the driver writes per draw live in each drawing context
    mglAssignDriverStorage(pptr);

    // Hand the MSL to Metal now rather than at the first draw. GL callers expect
    // shader problems at link time, and a program that only fails later reports
    // a successful link and then quietly draws nothing.
    if (pptr->link_status == GL_TRUE)
    {
        pptr->dirty_bits |= DIRTY_PROGRAM;

        if (ctx->mtl_funcs.mtlBindProgram(ctx, pptr) == false)
        {
            pptr->link_status = GL_FALSE;

            if (pptr->log == NULL)
                pptr->log = strdup("link failed: Metal rejected the generated MSL");
        }
    }

    if (pptr->link_status == GL_FALSE && pptr->log == NULL)
        pptr->log = strdup("link failed: no usable shader stage");

    reflectProgram(ctx, pptr);

    if (pptr->link_status == GL_TRUE && xfbVaryingsProblem(ctx, pptr) &&
        (pptr->shader_slots[_VERTEX_SHADER] || pptr->shader_slots[_TESS_EVALUATION_SHADER] ||
         pptr->shader_slots[_GEOMETRY_SHADER]))
    {
        pptr->link_status = GL_FALSE;
        free(pptr->log);
        pptr->log = strdup(xfbVaryingsProblem(ctx, pptr));
    }

    pptr->validate_status = pptr->link_status;

    if (pptr->link_status == GL_TRUE)
        mglResetSubroutines(ctx, pptr);

    /* Only call mtlBindProgram if Metal functions are initialized */
    if (ctx->mtl_funcs.mtlBindProgram) {
        ctx->mtl_funcs.mtlBindProgram(ctx, pptr);
    } else {
        MGL_INFO("WARNING: Metal functions not initialized, skipping mtlBindProgram\n");
    }

    ctx->error_suppress--;

    //ERROR_CHECK_RETURN(pptr->mtl_data, GL_INVALID_OPERATION);
}

static void useProgramLocked(GLMContext ctx, GLuint program);

void mglUseProgram(GLMContext ctx, GLuint program)
{
    pthread_mutex_t *held = programsLock(ctx);
    useProgramLocked(ctx, program);
    programsUnlock(held);
}

// The struct behind the name may not be the one current here, though the
// name is the same: another context's relink in use put a new one in its
// place (publishRelink), which binding the name again takes (GL 4.6 5.3.3
// rule 4). So this compares structs, never names.
static void useProgramLocked(GLMContext ctx, GLuint program)
{
    Program *pptr;

    // the program cannot change under feedback that is recording
    ERROR_CHECK_RETURN(!(ctx->state.transform_feedback && ctx->state.transform_feedback->active &&
                         !ctx->state.transform_feedback->paused), GL_INVALID_OPERATION);

    if (program)
    {
        pptr = findProgram(ctx, program);

        ERROR_CHECK_RETURN(pptr, mglProgramNameError(ctx, program));

        // the last link must have succeeded (GL 4.6 7.3): an executable kept
        // through a failed relink runs on only where it is already in use
        ERROR_CHECK_RETURN(pptr->link_status == GL_TRUE, GL_INVALID_OPERATION);

        mglResetSubroutines(ctx, pptr);
    }
    else
    {
        pptr = NULL;
    }

    if (ctx->state.program != pptr)
    {
        // the new reference first (moveProgramRef): the old struct may be the
        // last holder of this one
        moveProgramRef(ctx, &ctx->state.program, pptr);

        // the queryable GL_CURRENT_PROGRAM lives in a separate variable
        STATE_VAR(current_program) = pptr ? pptr->name : 0;

        // Only mark dirty when binding a valid program; unbinding keeps the
        // existing pipeline state
        if (pptr)
            ctx->state.dirty_bits |= DIRTY_PROGRAM;
    }

    // binding at one point re-attaches the program at all of this context's
    // (GL 4.6 5.3.3 rule 4): a bound pipeline's stages another context
    // relinked move now too, not at the next flush
    mglFollowRelinks(ctx);
}

// Copies a name into a caller's buffer the way the GL name queries do.
static void copyResourceName(const char *src, GLsizei bufSize, GLsizei *length, GLchar *dst)
{
    GLsizei n = 0;

    if (dst && bufSize > 0)
    {
        while (n < bufSize - 1 && src[n])
        {
            dst[n] = src[n];
            n++;
        }

        dst[n] = 0;
    }

    if (length)
        *length = n;
}

static void recordBinding(__typeof__(((Program *)0)->attrib_binds[0]) *binds, GLint *count,
                          const char *name, GLuint location, GLuint index)
{
    for (GLint i = 0; i < *count; i++)
        if (!strcmp(binds[i].name, name))
        {
            binds[i].location = location;
            binds[i].index = index;
            return;
        }

    if (*count >= 32)
        return;

    binds[*count].name = strdup(name);
    binds[*count].location = location;
    binds[*count].index = index;
    (*count)++;
}

void mglBindAttribLocation(GLMContext ctx, GLuint program, GLuint index, const GLchar *name)
{
    Program *ptr = findProgram(ctx, program);

    ERROR_CHECK_RETURN(ptr, mglProgramNameError(ctx, program));
    ERROR_CHECK_RETURN(name, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(index < ctx->state.max_vertex_attribs, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(strncmp(name, "gl_", 3) != 0, GL_INVALID_OPERATION);

    // takes effect at the next link, and a later call for the same name wins
    recordBinding(ptr->attrib_binds, &ptr->attrib_bind_count, name, index, 0);
}

void mglGetActiveAttrib(GLMContext ctx, GLuint program, GLuint index, GLsizei bufSize, GLsizei *length, GLint *size, GLenum *type, GLchar *name)
{
    Program *ptr = findProgram(ctx, program);
    SpirvResourceList *l;
    SpirvResource *res;

    ERROR_CHECK_RETURN(ptr, mglProgramNameError(ctx, program));
    ERROR_CHECK_RETURN(bufSize >= 0, GL_INVALID_VALUE);

    // vertex attributes are the vertex stage's inputs
    l = &ptr->spirv_resources_list[_VERTEX_SHADER][SPVC_RESOURCE_TYPE_STAGE_INPUT];

    // a failed link leaves no attribute to name (7.3)
    ERROR_CHECK_RETURN(ptr->link_status == GL_TRUE && index < l->count, GL_INVALID_VALUE);

    res = &l->list[index];

    if (size) *size = res->array_size ? res->array_size : 1;
    if (type) *type = res->gl_type;

    if (name) copyResourceName(res->name ? res->name : "", bufSize, length, name);
    else if (length) *length = 0;
}

// GetActiveUniform lives in uniforms.c, next to the reflection helpers

void mglGetAttachedShaders(GLMContext ctx, GLuint program, GLsizei maxCount, GLsizei *count, GLuint *shaders)
{
    Program *pptr = findProgram(ctx, program);
    GLsizei n = 0;

    ERROR_CHECK_RETURN(pptr, mglProgramNameError(ctx, program));
    ERROR_CHECK_RETURN(maxCount >= 0, GL_INVALID_VALUE);

    for (int i = 0; i < _MAX_SHADER_TYPES && n < maxCount; i++)
        for (int k = -1; k < MGL_STAGE_EXTRA_UNITS && n < maxCount; k++)
        {
            Shader *sh = k < 0 ? pptr->shader_slots[i] : pptr->also_attached[i][k];

            if (sh == NULL)
                continue;

            if (shaders)
                shaders[n] = sh->name;

            n++;
        }

    if (count)
        *count = n;
}

// How many locations one element of a vertex input takes: one per column.
static GLint matrixColumns(GLenum type)
{
    switch (type)
    {
        case GL_FLOAT_MAT2: case GL_FLOAT_MAT2x3: case GL_FLOAT_MAT2x4:
        case GL_DOUBLE_MAT2: case GL_DOUBLE_MAT2x3: case GL_DOUBLE_MAT2x4:
            return 2;
        case GL_FLOAT_MAT3: case GL_FLOAT_MAT3x2: case GL_FLOAT_MAT3x4:
        case GL_DOUBLE_MAT3: case GL_DOUBLE_MAT3x2: case GL_DOUBLE_MAT3x4:
            return 3;
        case GL_FLOAT_MAT4: case GL_FLOAT_MAT4x2: case GL_FLOAT_MAT4x3:
        case GL_DOUBLE_MAT4: case GL_DOUBLE_MAT4x2: case GL_DOUBLE_MAT4x3:
            return 4;
        default:
            return 1;
    }
}

GLint mglAttribLocationOf(Program *ptr, const GLchar *name);

GLint  mglGetAttribLocation(GLMContext ctx, GLuint program, const GLchar *name)
{
	if (isProgram(ctx, program) == GL_FALSE)
	{
		ERROR_RETURN_VALUE(mglProgramNameError(ctx, program), -1);

		return -1;
	}

	Program *ptr;

	ptr = getProgram(ctx, program);

	// this used to assert on the name and then dereference the pointer
	ERROR_CHECK_RETURN_VALUE(ptr, GL_INVALID_OPERATION, -1);

	// a link that failed assigns no locations (GL 4.6 7.3.1), whatever
	// executable runs on
	if (ptr->link_status != GL_TRUE)
	{
		ERROR_RETURN_VALUE(GL_INVALID_OPERATION, -1);

		return -1;
	}

	return mglAttribLocationOf(ptr, name);
}

// An attribute's location in the executable the program runs, the one kept
// after a failed relink; for MGL's own copies of the program (GL 4.6 7.3)
GLint mglAttribLocationOf(Program *ptr, const GLchar *name)
{
	// An array attribute takes one location per element, and GL lets the
	// caller ask for any of them by index.
	char base[256];
	GLint element = 0;
	const char *bracket = strchr(name, '[');

	if (bracket)
	{
		size_t n = (size_t)(bracket - name);

		if (n >= sizeof(base))
			return -1;

		memcpy(base, name, n);
		base[n] = 0;
		element = atoi(bracket + 1);

		if (element < 0)
			return -1;
	}
	else
	{
		if (strlen(name) >= sizeof(base))
			return -1;

		strcpy(base, name);
	}

	{
		SpirvResourceList *l = &ptr->spirv_resources_list[_VERTEX_SHADER][SPVC_RESOURCE_TYPE_STAGE_INPUT];

		for (GLuint i = 0; i < l->count; i++)
		{
			if (l->list[i].name == NULL || strcmp(l->list[i].name, base))
				continue;

			if (element > 0 && (GLuint)element >= l->list[i].array_size)
				return -1;

			// an element of an array of matrices is a column per location on
			return (GLint)l->list[i].location + element * matrixColumns(l->list[i].gl_type);
		}
	}

	return -1;
}

// a failed link leaves nothing to report (7.3), whatever executable runs on
static int programResourceCount(Program *ptr, int res_type)
{
    int n = 0;

    if (ptr->link_status != GL_TRUE)
        return 0;

    // attributes are the vertex stage's inputs only
    int last = res_type == SPVC_RESOURCE_TYPE_STAGE_INPUT ? _VERTEX_SHADER + 1 : _MAX_SHADER_TYPES;

    for (int stage = _VERTEX_SHADER; stage < last; stage++)
    {
        SpirvResourceList *list = &ptr->spirv_resources_list[stage][res_type];

        for (GLuint i = 0; i < list->count; i++)
        {
            // the same block or buffer named in two stages is one resource
            if (res_type == SPVC_RESOURCE_TYPE_UNIFORM_BUFFER ||
                res_type == SPVC_RESOURCE_TYPE_STORAGE_BUFFER)
            {
                if (programResourceSeenEarlier(ptr, res_type, stage, i))
                    continue;

                // an instance array is one block per element
                n += list->list[i].array_size > 1 ? list->list[i].array_size : 1;
                continue;
            }

            // MGL's own rewrite uniforms are not the application's
            if (mglIsDriverUniform(list->list[i].name))
                continue;

            n++;
        }
    }

    return n;
}

int mglActiveUniformCount(Program *ptr);
int mglActiveUniformMaxLength(Program *ptr);

static bool linkedFromSpirv(Program *ptr)
{
    for (int st = 0; st < _MAX_SHADER_TYPES; st++)
        if (ptr->shader_slots[st] && ptr->shader_slots[st]->spirv_binary)
            return true;

    return false;
}

static int programLongestName(Program *ptr, int res_type)
{
    int longest = 0;

    if (ptr->link_status != GL_TRUE)
        return 0;

    // attributes are the vertex stage's inputs only
    int last = res_type == SPVC_RESOURCE_TYPE_STAGE_INPUT ? _VERTEX_SHADER + 1 : _MAX_SHADER_TYPES;

    for (int stage = _VERTEX_SHADER; stage < last; stage++)
    {
        SpirvResourceList *list = &ptr->spirv_resources_list[stage][res_type];

        for (GLuint i = 0; i < list->count; i++)
        {
            int len;

            if (mglIsDriverUniform(list->list[i].name))
                continue;

            len = (int)strlen(list->list[i].name) + 1;

            if (len > longest) longest = len;
        }
    }

    return longest;
}

void mglGetProgramiv(GLMContext ctx, GLuint program, GLenum pname, GLint *params)
{
    Program *pptr = findProgram(ctx, program);
    ERROR_CHECK_RETURN(pptr, mglProgramNameError(ctx, program));
    
    switch (pname) {
        case GL_PROGRAM_SEPARABLE:
            *params = pptr->linked_separable;
            break;

        case GL_LINK_STATUS:
            *params = pptr->link_status;
            break;
        case GL_COMPLETION_STATUS_KHR:
            *params = GL_TRUE;
            break;
        case GL_PROGRAM_BINARY_RETRIEVABLE_HINT:
            *params = pptr->binary_retrievable_hint;
            break;
        case GL_PROGRAM_BINARY_LENGTH:
            *params = 0;
            break;
        case GL_DELETE_STATUS:
            *params = pptr->delete_status;
            break;
        case GL_VALIDATE_STATUS:
            *params = pptr->validate_status;
            break;
        case GL_INFO_LOG_LENGTH:
            *params = pptr->log ? (GLint)strlen(pptr->log) + 1 : 0;
            break;
        case GL_ATTACHED_SHADERS:
            {
                int count = 0;
                for (int i = 0; i < _MAX_SHADER_TYPES; i++) {
                    if (pptr->shader_slots[i]) count++;
                    for (int k = 0; k < MGL_STAGE_EXTRA_UNITS; k++)
                        if (pptr->also_attached[i][k]) count++;
                }
                *params = count;
            }
            break;
        case GL_ACTIVE_UNIFORMS:
            *params = mglActiveUniformCount(pptr);
            break;

        case GL_ACTIVE_UNIFORM_MAX_LENGTH:
            // ARB_gl_spirv: a SPIR-V program has no names, only the null
            if (pptr->link_status != GL_TRUE) { *params = 0; break; }
            if (linkedFromSpirv(pptr)) { *params = 1; break; }
            *params = mglActiveUniformMaxLength(pptr);
            break;

        case GL_ACTIVE_ATTRIBUTES:
            *params = programResourceCount(pptr, SPVC_RESOURCE_TYPE_STAGE_INPUT);
            break;

        case GL_ACTIVE_ATTRIBUTE_MAX_LENGTH:
            if (pptr->link_status != GL_TRUE) { *params = 0; break; }
            if (linkedFromSpirv(pptr)) { *params = 1; break; }
            *params = programLongestName(pptr, SPVC_RESOURCE_TYPE_STAGE_INPUT);
            break;

        case GL_ACTIVE_UNIFORM_BLOCKS:
            *params = programResourceCount(pptr, SPVC_RESOURCE_TYPE_UNIFORM_BUFFER);
            break;

        case GL_ACTIVE_UNIFORM_BLOCK_MAX_NAME_LENGTH:
            if (pptr->link_status != GL_TRUE) { *params = 0; break; }
            if (linkedFromSpirv(pptr)) { *params = 1; break; }
            *params = programLongestName(pptr, SPVC_RESOURCE_TYPE_UNIFORM_BUFFER);
            break;

        case GL_ACTIVE_ATOMIC_COUNTER_BUFFERS:
            *params = pptr->link_status == GL_TRUE ? pptr->resources.count[MGL_RES_ATOMIC_BUFFER] : 0;
            break;

        // GL 4.6 section 11.1.2.1: what the last link took, not what
        // glTransformFeedbackVaryings has set for the next one
        case GL_TRANSFORM_FEEDBACK_VARYINGS:
            *params = pptr->link_status == GL_TRUE ? pptr->linked_xfb_count : 0;
            break;

        case GL_TRANSFORM_FEEDBACK_VARYING_MAX_LENGTH:
            if (linkedFromSpirv(pptr)) { *params = 1; break; }
            *params = 0;

            for (GLsizei v = 0; pptr->link_status == GL_TRUE && v < pptr->linked_xfb_count; v++)
                if (pptr->linked_xfb_varyings[v] && (GLint)strlen(pptr->linked_xfb_varyings[v]) + 1 > *params)
                    *params = (GLint)strlen(pptr->linked_xfb_varyings[v]) + 1;
            break;

        case GL_TRANSFORM_FEEDBACK_BUFFER_MODE:
            *params = pptr->linked_xfb_mode ? pptr->linked_xfb_mode : GL_INTERLEAVED_ATTRIBS;
            break;
        case GL_COMPUTE_WORK_GROUP_SIZE:
            // only a successfully linked program with a compute stage has one
            ERROR_CHECK_RETURN(pptr->link_status == GL_TRUE && pptr->stage_src[_COMPUTE_SHADER],
                               GL_INVALID_OPERATION);
            params[0] = pptr->local_workgroup_size.x;
            params[1] = pptr->local_workgroup_size.y;
            params[2] = pptr->local_workgroup_size.z;
            break;
        // GL_EXT_mesh_shader, what the linked stages declared
        case GL_TASK_WORK_GROUP_SIZE_EXT:
            ERROR_CHECK_RETURN(pptr->link_status == GL_TRUE && pptr->spirv[_TASK_SHADER].ir, GL_INVALID_OPERATION);
            for (int i = 0; i < 3; i++)
                params[i] = (GLint)pptr->mesh.task_size[i];
            break;

        case GL_MESH_WORK_GROUP_SIZE_EXT:
        case GL_MESH_VERTICES_OUT_EXT:
        case GL_MESH_PRIMITIVES_OUT_EXT:
        case GL_MESH_OUTPUT_TYPE_EXT:
            ERROR_CHECK_RETURN(pptr->link_status == GL_TRUE && pptr->spirv[_MESH_SHADER].ir, GL_INVALID_OPERATION);
            if (pname == GL_MESH_WORK_GROUP_SIZE_EXT)
                for (int i = 0; i < 3; i++)
                    params[i] = (GLint)pptr->mesh.mesh_size[i];
            else
                *params = pname == GL_MESH_VERTICES_OUT_EXT ? (GLint)pptr->mesh.max_vertices :
                          pname == GL_MESH_PRIMITIVES_OUT_EXT ? (GLint)pptr->mesh.max_primitives :
                          (GLint)pptr->mesh.output_type;
            break;

        // what the tessellation stages declared, read out of their SPIR-V
        case GL_TESS_CONTROL_OUTPUT_VERTICES:
            *params = (GLint)pptr->tess.out_control_points;
            break;

        // as the evaluation shader declared them, whatever Metal is running
        case GL_TESS_GEN_MODE:
            *params = pptr->tess.gl_domain == 1 ? GL_QUADS :
                      pptr->tess.gl_domain == 2 ? GL_ISOLINES : GL_TRIANGLES;
            break;

        case GL_TESS_GEN_SPACING:
            *params = pptr->tess.gl_spacing == 1 ? GL_FRACTIONAL_EVEN :
                      pptr->tess.gl_spacing == 2 ? GL_FRACTIONAL_ODD : GL_EQUAL;
            break;

        case GL_TESS_GEN_VERTEX_ORDER:
            *params = pptr->tess.gl_cw ? GL_CW : GL_CCW;
            break;

        case GL_TESS_GEN_POINT_MODE:
            *params = pptr->tess.gl_points ? GL_TRUE : GL_FALSE;
            break;

        // the geometry stage's layout, which only a program linked with one has
        case GL_GEOMETRY_VERTICES_OUT:
        case GL_GEOMETRY_INPUT_TYPE:
        case GL_GEOMETRY_OUTPUT_TYPE:
        case GL_GEOMETRY_SHADER_INVOCATIONS:
            ERROR_CHECK_RETURN(pptr->link_status == GL_TRUE && pptr->stage_src[_GEOMETRY_SHADER], GL_INVALID_OPERATION);
        {
            // a program with only this stage never built the geometry
            // pipeline, so its layout is read from the source here
            GeometryInfo scanned;
            const GeometryInfo *gi = &pptr->geom;

            memset(&scanned, 0, sizeof(scanned));

            if (gi->max_vertices == 0 && mglRewriteGeometryShader(pptr->stage_src[_GEOMETRY_SHADER], &scanned, false))
                gi = &scanned;

            *params = pname == GL_GEOMETRY_VERTICES_OUT ? gi->max_vertices :
                      pname == GL_GEOMETRY_INPUT_TYPE ? (GLint)gi->in_primitive :
                      pname == GL_GEOMETRY_OUTPUT_TYPE ? (GLint)gi->out_primitive :
                      (gi->invocations > 0 ? gi->invocations : 1);

            mglFreeGeometryInfo(&scanned);
            break;
        }

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
    }
}

void mglGetProgramInfoLog(GLMContext ctx, GLuint program, GLsizei bufSize, GLsizei *length, GLchar *infoLog)
{
    Program *pptr = findProgram(ctx, program);
    ERROR_CHECK_RETURN(pptr, mglProgramNameError(ctx, program));
    
    ERROR_CHECK_RETURN(bufSize >= 0, GL_INVALID_VALUE);

    const char *src = pptr->log ? pptr->log : "";
    GLsizei n = 0;

    if (infoLog && bufSize > 0)
    {
        while (n < bufSize - 1 && src[n])
        {
            infoLog[n] = src[n];
            n++;
        }

        infoLog[n] = 0;
    }

    if (length)
        *length = n;
}



#pragma mark program pipelines
void mglGenProgramPipelines(GLMContext ctx, GLsizei n, GLuint *pipelines)
{
    for (GLsizei i = 0; i < n; i++)
    {
        pipelines[i] = getNewName(&STATE(program_pipeline_table));
        getProgramPipeline(ctx, pipelines[i]);
    }
}

GLboolean mglIsProgramPipeline(GLMContext ctx, GLuint pipeline)
{
    ProgramPipeline *ptr = findProgramPipeline(ctx, pipeline);
    return ptr && ptr->created ? GL_TRUE : GL_FALSE;
}

void mglDropPipelineProgram(GLMContext ctx, ProgramPipeline *pp);
static void setPipelineStage(GLMContext ctx, ProgramPipeline *pp, int stage, Program *p);

void mglDeleteProgramPipelines(GLMContext ctx, GLsizei n, const GLuint *pipelines)
{
    for (GLsizei i = 0; i < n; i++)
    {
        if (pipelines[i] == 0)
            continue;
            
        ProgramPipeline *ptr = findProgramPipeline(ctx, pipelines[i]);
        if (!ptr)
            continue;
            
        // If deleting currently bound pipeline, unbind it
        if (STATE(program_pipeline) && STATE(program_pipeline)->name == pipelines[i])
        {
            STATE(program_pipeline) = NULL;
            STATE(var.program_pipeline_binding) = 0;
        }
        
        mglDropPipelineProgram(ctx, ptr);

        for (int s = 0; s < _MAX_SHADER_TYPES; s++)
            setPipelineStage(ctx, ptr, s, NULL);
        setPipelineActive(ctx, ptr, NULL);

        // Remove from hash table and free
        deleteHashElement(&STATE(program_pipeline_table), pipelines[i]);
        mglForgetObjectLabel(ctx, GL_PROGRAM_PIPELINE, pipelines[i], NULL);
        free(ptr);
    }
}

void mglBindProgramPipeline(GLMContext ctx, GLuint pipeline)
{
    if (pipeline == 0)
    {
        STATE(program_pipeline) = NULL;
        STATE(var.program_pipeline_binding) = 0;
        STATE(dirty_bits) |= DIRTY_PROGRAM;
        return;
    }
    
    // only a name GenProgramPipelines handed out may be bound
    ProgramPipeline *ptr = findProgramPipeline(ctx, pipeline);

    ERROR_CHECK_RETURN(ptr, GL_INVALID_OPERATION);

    ptr->created = GL_TRUE;
    STATE(program_pipeline) = ptr;
    STATE(var.program_pipeline_binding) = pipeline;
    STATE(dirty_bits) |= DIRTY_PROGRAM;

    // binding it again re-attaches its stages: one another context relinked
    // takes the new executable (GL 4.6 5.3.2), and so does this context's
    // program, rebinding at one point being a rebinding at all (5.3.3 rule 4)
    mglFollowRelinks(ctx);

    // binding a pipeline resets its stages' subroutine choices, as
    // glUseProgram does for a program
    for (int s = 0; s < _MAX_SHADER_TYPES; s++)
        if (ptr->stage_programs[s] && ptr->stage_programs[s]->executable)
            mglResetSubroutines(ctx, ptr->stage_programs[s]);
}

// A context going away while its share group lives on: the programs its
// pipelines name are no longer in use through them.
void mglReleasePipelineStages(GLMContext ctx)
{
    for (size_t k = 0; k < STATE(program_pipeline_table).size; k++)
    {
        ProgramPipeline *pp = (ProgramPipeline *)STATE(program_pipeline_table).keys[k].data;

        if (pp == NULL)
            continue;

        // as deleting the pipeline would: a deleted program, or one a relink
        // replaced, that only these held goes now
        for (int s = 0; s < _MAX_SHADER_TYPES; s++)
            setPipelineStage(ctx, pp, s, NULL);
        setPipelineActive(ctx, pp, NULL);
    }
}

// A pipeline stage holds its program the way glUseProgram does, so deleting
// the program only flags it until the last stage lets go.
static void setPipelineStage(GLMContext ctx, ProgramPipeline *pp, int stage, Program *p)
{
    Program *old = pp->stage_programs[stage];

    if (old == p)
        return;

    pthread_mutex_t *held = programsLock(ctx);

    if (p)
    {
        p->refcount++;
        p->pipeline_refs++;
    }

    pp->stage_programs[stage] = p;

    if (old)
        old->pipeline_refs--;
    if (old && --old->refcount == 0 && old->delete_status)
        freeDeletedProgram(ctx, old);

    programsUnlock(held);
}

// glActiveShaderProgram's program is held the same way, so neither a deletion
// nor a relink in another context (publishRelink) frees it under the pipeline
static void setPipelineActive(GLMContext ctx, ProgramPipeline *pp, Program *p)
{
    Program *old = pp->active;

    if (old == p)
        return;

    pthread_mutex_t *held = programsLock(ctx);

    if (p)
        p->refcount++;

    pp->active = p;

    if (old && --old->refcount == 0 && old->delete_status)
        freeDeletedProgram(ctx, old);

    programsUnlock(held);
}

// The struct that now carries the GL program object a replaced struct was:
// the last of its successors, which each held the next. Under the program
// table's lock.
static Program *liveProgramFor(GLMContext ctx, Program *old)
{
    Program *now = old->successor;

    while (now && now->superseded)
        now = now->successor;

    return now;
}

static bool programSuperseded(const Program *p)
{
    return p && __atomic_load_n(&p->superseded, __ATOMIC_RELAXED);
}

static bool pipelineSuperseded(const ProgramPipeline *pp)
{
    for (int s = 0; s < _MAX_SHADER_TYPES; s++)
        if (programSuperseded(pp->stage_programs[s]))
            return true;

    return programSuperseded(pp->active);
}

// Moves a pipeline's stages, and its active program, off structs a relink in
// another context replaced and onto the program now under the same name, as
// glUseProgramStages with that program would (GL 4.6 5.3.2: binding a
// container again re-attaches what it holds).
static void followPipelineRelinks(GLMContext ctx, ProgramPipeline *pp)
{
    bool moved = false;

    pthread_mutex_t *held = programsLock(ctx);

    for (int s = 0; s < _MAX_SHADER_TYPES; s++)
    {
        Program *old = pp->stage_programs[s], *now;

        if (!programSuperseded(old) || (now = liveProgramFor(ctx, old)) == NULL)
            continue;

        setPipelineStage(ctx, pp, s, now->stage_src[s] ? now : NULL);
        moved = true;
    }

    if (programSuperseded(pp->active))
    {
        Program *now = liveProgramFor(ctx, pp->active);

        if (now)
            setPipelineActive(ctx, pp, now);
    }

    programsUnlock(held);

    if (moved)
    {
        mglDropPipelineProgram(ctx, pp);
        pp->validated = GL_FALSE;
        STATE(dirty_bits) |= DIRTY_PROGRAM;

        for (int s = 0; s < _MAX_SHADER_TYPES; s++)
            if (pp->stage_programs[s] && pp->stage_programs[s]->executable)
                mglResetSubroutines(ctx, pp->stage_programs[s]);
    }
}

// A context still drawing with a struct a relink in another context replaced
// moves to the new one at its own frame boundary and at glFlush and glFinish,
// as binding it again would. GL 4.6 5.3.3 rule 3 lets it draw with either
// executable until it binds again; this bounds how long it keeps the old one
// for an application that sets its program once and never binds it again
// while a loader context relinks it. One test per call when nothing was
// relinked. Feedback that is active, paused or not, keeps its program: a
// paused recording resumes with the executable it began with (GL 4.6 13.3.2
// lets no relink change it; mglLinkProgram refuses one).
void mglFollowRelinks(GLMContext ctx)
{
    Program *p = ctx->state.program;
    ProgramPipeline *pp = STATE(program_pipeline);
    TransformFeedback *tf = ctx->state.transform_feedback;

    if (!programSuperseded(p) && !(pp && pipelineSuperseded(pp)))
        return;

    // This also leaves a bound pipeline's stages that the feedback does not
    // record with on their old executables until the first flush, swap or
    // bind after End. GL allows that (5.3.3 rule 3), and it costs nothing
    // while recording.
    if (tf && tf->active)
        return;

    if (programSuperseded(p))
    {
        pthread_mutex_t *held = programsLock(ctx);

        Program *now = liveProgramFor(ctx, p);

        if (now)
        {
            moveProgramRef(ctx, &ctx->state.program, now);
            STATE_VAR(current_program) = now->name;
            ctx->state.dirty_bits |= DIRTY_PROGRAM;
            mglResetSubroutines(ctx, now);
        }

        programsUnlock(held);
    }

    if (pp && pipelineSuperseded(pp))
        followPipelineRelinks(ctx, pp);
}

// GL 4.6 13.3.2: "An INVALID_OPERATION error is generated by ... LinkProgram
// or ProgramBinary if program is the name of a program being used by one or
// more transform feedback objects, even if the objects are not currently
// bound or are paused". A feedback object uses the program whose outputs it
// records from BeginTransformFeedback to EndTransformFeedback. It holds that
// struct, a reference and a count in xfb_users, which every context's link
// reads under the share group's lock (relinkInUse), so no context relinks it
// while any feedback object records with it, and a feedback object never
// records with a struct a relink replaced.
//
// Begin takes the lock, moves the context to the struct a relink elsewhere
// put in its program's place (as a flush would), and holds the program before
// letting go, so no relink can publish in between.
pthread_mutex_t *mglFeedbackBeginLock(GLMContext ctx)
{
    pthread_mutex_t *held = programsLock(ctx);

    mglFollowRelinks(ctx);
    return held;
}

void mglFeedbackBeginUnlock(pthread_mutex_t *held)
{
    programsUnlock(held);
}

// between mglFeedbackBeginLock and mglFeedbackBeginUnlock
void mglHoldFeedbackProgram(GLMContext ctx, TransformFeedback *tf, Program *p)
{
    (void)ctx;
    tf->program = p;
    p->refcount++;
    __atomic_add_fetch(&p->xfb_users, 1, __ATOMIC_RELEASE);
}

// at End, and for an object that is still recording when its context goes
void mglReleaseFeedbackProgram(GLMContext ctx, TransformFeedback *tf)
{
    Program *p = tf->program;

    if (p == NULL)
        return;

    pthread_mutex_t *held = programsLock(ctx);

    tf->program = NULL;
    __atomic_sub_fetch(&p->xfb_users, 1, __ATOMIC_RELEASE);
    if (--p->refcount == 0 && p->delete_status)
        freeDeletedProgram(ctx, p);
    programsUnlock(held);
}

// A program for a pipeline stage: zero, or a linked separable program. Raises
// the error GL gives for anything else and returns false.
static bool pipelineStageProgram(GLMContext ctx, GLuint program, bool need_separable, Program **out)
{
    *out = NULL;

    if (program == 0)
        return true;

    Program *pptr = findProgram(ctx, program);

    if (pptr == NULL)
    {
        // a shader's name is the wrong kind of object, anything else no object
        STATE(error) = findShader(ctx, program) ? GL_INVALID_OPERATION : GL_INVALID_VALUE;
        return false;
    }

    if (pptr->link_status != GL_TRUE || (need_separable && !pptr->linked_separable))
    {
        STATE(error) = GL_INVALID_OPERATION;
        return false;
    }

    *out = pptr;
    return true;
}

void mglUseProgramStages(GLMContext ctx, GLuint pipeline, GLbitfield stages, GLuint program)
{
    static const struct { GLbitfield bit; int stage; } map[] = {
        { GL_VERTEX_SHADER_BIT, _VERTEX_SHADER },
        { GL_TESS_CONTROL_SHADER_BIT, _TESS_CONTROL_SHADER },
        { GL_TESS_EVALUATION_SHADER_BIT, _TESS_EVALUATION_SHADER },
        { GL_GEOMETRY_SHADER_BIT, _GEOMETRY_SHADER },
        { GL_FRAGMENT_SHADER_BIT, _FRAGMENT_SHADER },
        { GL_COMPUTE_SHADER_BIT, _COMPUTE_SHADER },
    };
    GLbitfield known = 0;
    ProgramPipeline *pipe_ptr = findProgramPipeline(ctx, pipeline);
    Program *prog_ptr;

    ERROR_CHECK_RETURN(pipe_ptr, GL_INVALID_OPERATION);

    for (unsigned i = 0; i < sizeof(map) / sizeof(map[0]); i++)
        known |= map[i].bit;

    ERROR_CHECK_RETURN(stages == GL_ALL_SHADER_BITS || (stages & ~known) == 0, GL_INVALID_VALUE);

    if (!pipelineStageProgram(ctx, program, true, &prog_ptr))
        return;

    pipe_ptr->created = GL_TRUE;

    // a program with nothing for a stage leaves that stage empty
    for (unsigned i = 0; i < sizeof(map) / sizeof(map[0]); i++)
        if (stages & map[i].bit)
            setPipelineStage(ctx, pipe_ptr, map[i].stage,
                             prog_ptr && prog_ptr->stage_src[map[i].stage] ? prog_ptr : NULL);

    pipe_ptr->validated = GL_FALSE;
    STATE(dirty_bits) |= DIRTY_PROGRAM;

    // a program put in a pipeline starts its subroutines over
    if (prog_ptr && prog_ptr->executable)
        mglResetSubroutines(ctx, prog_ptr);
}

/* ---------- subroutines ---------- */

bool validShaderType(GLenum shadertype)
{
    switch (shadertype)
    {
        case GL_VERTEX_SHADER:
        case GL_FRAGMENT_SHADER:
        case GL_GEOMETRY_SHADER:
        case GL_TESS_CONTROL_SHADER:
        case GL_TESS_EVALUATION_SHADER:
        case GL_COMPUTE_SHADER:
            return true;
    }

    return false;
}

// ---------------------------------------------------------------------------
// Subroutines. subroutines.c rewrote them out of the GLSL before glslang saw
// it and left a record of what it found on the shader; these queries answer
// from that record, and the uniform write lands in the int it generated.
// ---------------------------------------------------------------------------

GLuint glShaderTypeToGLMType(GLuint type);
GLint mglGetUniformLocation(GLMContext ctx, GLuint program, const GLchar *name);
void programUniformWrite(GLMContext ctx, Program *pptr, GLint location, const void *ptr, GLsizei size);

static SubroutineInfo *stageSubroutines(Program *pptr, GLenum shadertype)
{
    int stage = glShaderTypeToGLMType(shadertype);

    if (stage < 0 || stage >= _MAX_SHADER_TYPES)
        return NULL;

    // the program's own copy, since the shader it came from may be long gone
    return &pptr->subroutines[stage];
}

static GLuint subroutineSize(const SubroutineInfo *si, GLuint u)
{
    return si->uniform_array_size[u] ? si->uniform_array_size[u] : 1;
}

static bool subroutineExplicitOverlap(const SubroutineInfo *si, GLint at, GLuint n)
{
    for (GLuint j = 0; j < si->uniform_count; j++)
    {
        GLint loc = si->uniform_location ? si->uniform_location[j] : -1;

        if (loc >= 0 && at < loc + (GLint)subroutineSize(si, j) && loc < at + (GLint)n)
            return true;
    }

    return false;
}

// Where uniform u's locations start. A declared location stays put; the rest
// fill the gaps in order.
static GLint subroutineBase(const SubroutineInfo *si, GLuint u)
{
    GLint next = 0;

    if (si->uniform_location && si->uniform_location[u] >= 0)
        return si->uniform_location[u];

    for (GLuint j = 0; j <= u; j++)
    {
        if (si->uniform_location && si->uniform_location[j] >= 0)
            continue;

        while (subroutineExplicitOverlap(si, next, subroutineSize(si, j)))
            next++;

        if (j == u)
            return next;

        next += (GLint)subroutineSize(si, j);
    }

    return next;
}

// GL counts one location per array element, so an array of two takes two.
static GLuint subroutineLocationCount(const SubroutineInfo *si)
{
    GLuint top = 0;

    for (GLuint i = 0; i < si->uniform_count; i++)
    {
        GLuint end = (GLuint)subroutineBase(si, i) + subroutineSize(si, i);

        if (end > top)
            top = end;
    }

    return top;
}

// Which uniform a location belongs to, and which element of it.
static int subroutineUniformAt(const SubroutineInfo *si, GLuint location, GLuint *element)
{
    for (GLuint i = 0; i < si->uniform_count; i++)
    {
        GLuint base = (GLuint)subroutineBase(si, i);

        if (location >= base && location < base + subroutineSize(si, i))
        {
            if (element)
                *element = location - base;

            return (int)i;
        }
    }

    return -1;
}

static GLint subroutineLocationOf(const SubroutineInfo *si, const char *name)
{
    char base[256];
    const char *open = strchr(name, '[');

    snprintf(base, sizeof(base), "%.*s", open ? (int)(open - name) : (int)strlen(name), name);

    for (GLuint i = 0; i < si->uniform_count; i++)
    {
        if (si->uniform_names[i] == NULL || strcmp(si->uniform_names[i], base))
            continue;

        // u[i][j] counts along the declared dimensions, last one fastest
        int dims[8], ndims = 0, idx[8] = { 0 }, nidx = 0;
        const char *d = si->uniform_dims ? si->uniform_dims[i] : NULL;

        for (; d && (d = strchr(d, '[')) && ndims < 8; d++)
            dims[ndims++] = atoi(d + 1);

        for (const char *q = open; q && (q = strchr(q, '[')); q++)
        {
            if (nidx == 8)
                return -1;
            idx[nidx++] = atoi(q + 1);
        }

        if (ndims == 0)
        {
            ndims = 1;
            dims[0] = (int)subroutineSize(si, i);
        }

        if (nidx > ndims)
            return -1;

        GLint element = 0;

        for (int k = 0; k < ndims; k++)
        {
            if (idx[k] < 0 || idx[k] >= dims[k])
                return -1;
            element = element * dims[k] + idx[k];
        }

        if ((GLuint)element >= subroutineSize(si, i))
            return -1;

        return subroutineBase(si, i) + element;
    }

    return -1;
}

void mglGetActiveSubroutineName(GLMContext ctx, GLuint program, GLenum shadertype, GLuint index, GLsizei bufSize, GLsizei *length, GLchar *name)
{
    Program *pptr = findProgram(ctx, program);
    SubroutineInfo *si;

    ERROR_CHECK_RETURN(pptr, mglProgramNameError(ctx, program));
    ERROR_CHECK_RETURN(bufSize >= 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(validShaderType(shadertype), GL_INVALID_ENUM);

    si = stageSubroutines(pptr, shadertype);

    GLint slot = mglSubroutineSlot(si, index);

    ERROR_CHECK_RETURN(slot >= 0, GL_INVALID_VALUE);

    copyResourceName(si->fn_names[slot], bufSize, length, name);
}

void mglGetActiveSubroutineUniformiv(GLMContext ctx, GLuint program, GLenum shadertype, GLuint index, GLenum pname, GLint *values)
{
    Program *pptr = findProgram(ctx, program);
    SubroutineInfo *si;

    ERROR_CHECK_RETURN(pptr, mglProgramNameError(ctx, program));
    ERROR_CHECK_RETURN(values, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(validShaderType(shadertype), GL_INVALID_ENUM);

    si = stageSubroutines(pptr, shadertype);

    ERROR_CHECK_RETURN(si && index < si->uniform_count, GL_INVALID_VALUE);

    switch (pname)
    {
        case GL_NUM_COMPATIBLE_SUBROUTINES:
            values[0] = (GLint)si->uniform_compatible[index];
            break;

        case GL_COMPATIBLE_SUBROUTINES:
            // MGL keeps one dispatcher per uniform and numbers every
            // subroutine in the stage, so the compatible set is the set of
            // functions that dispatcher switches on
            for (GLuint i = 0, n = 0; i < si->fn_count; i++)
                if (mglSubroutineCompatible(si, index, i))
                    values[n++] = (GLint)si->fn_index[i];
            break;

        case GL_UNIFORM_SIZE:
            values[0] = (GLint)(si->uniform_array_size[index] ? si->uniform_array_size[index] : 1);
            break;

        case GL_UNIFORM_NAME_LENGTH:
            values[0] = (GLint)strlen(si->uniform_names[index]) + 1;
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
    }
}

void mglGetActiveSubroutineUniformName(GLMContext ctx, GLuint program, GLenum shadertype, GLuint index, GLsizei bufSize, GLsizei *length, GLchar *name)
{
    Program *pptr = findProgram(ctx, program);
    SubroutineInfo *si;

    ERROR_CHECK_RETURN(pptr, mglProgramNameError(ctx, program));
    ERROR_CHECK_RETURN(bufSize >= 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(validShaderType(shadertype), GL_INVALID_ENUM);

    si = stageSubroutines(pptr, shadertype);

    ERROR_CHECK_RETURN(si && index < si->uniform_count, GL_INVALID_VALUE);

    copyResourceName(si->uniform_names[index], bufSize, length, name);
}

GLuint mglGetSubroutineIndex(GLMContext ctx, GLuint program, GLenum shadertype, const GLchar *name)
{
    Program *pptr = findProgram(ctx, program);
    SubroutineInfo *si;

    ERROR_CHECK_RETURN_VALUE(pptr, mglProgramNameError(ctx, program), GL_INVALID_INDEX);
    ERROR_CHECK_RETURN_VALUE(name, GL_INVALID_VALUE, GL_INVALID_INDEX);
    ERROR_CHECK_RETURN_VALUE(validShaderType(shadertype), GL_INVALID_ENUM, GL_INVALID_INDEX);

    // GetProgramResourceIndex, which it is (GL 4.6 7.10), raises no error
    // for a failed link (7.3.1): nothing is found, though an executable from
    // before may still run
    if (pptr->link_status != GL_TRUE)
        return GL_INVALID_INDEX;

    si = stageSubroutines(pptr, shadertype);

    if (si == NULL)
        return GL_INVALID_INDEX;

    for (GLuint i = 0; i < si->fn_count; i++)
        if (si->fn_names[i] && !strcmp(si->fn_names[i], name))
            return si->fn_index[i];

    return GL_INVALID_INDEX;
}

GLint mglGetSubroutineUniformLocation(GLMContext ctx, GLuint program, GLenum shadertype, const GLchar *name)
{
    Program *pptr = findProgram(ctx, program);
    SubroutineInfo *si;

    ERROR_CHECK_RETURN_VALUE(pptr, mglProgramNameError(ctx, program), -1);
    ERROR_CHECK_RETURN_VALUE(name, GL_INVALID_VALUE, -1);
    ERROR_CHECK_RETURN_VALUE(validShaderType(shadertype), GL_INVALID_ENUM, -1);
    ERROR_CHECK_RETURN_VALUE(pptr->link_status == GL_TRUE, GL_INVALID_OPERATION, -1);

    si = stageSubroutines(pptr, shadertype);

    return si ? subroutineLocationOf(si, name) : -1;
}

// The program whose subroutine state a call means: the current program, or
// with only a pipeline bound, the pipeline's program for that stage
static Program *subroutineProgram(GLMContext ctx, GLenum shadertype)
{
    if (ctx->state.program)
        return ctx->state.program;

    if (ctx->state.program_pipeline && validShaderType(shadertype))
        return ctx->state.program_pipeline->stage_programs[glShaderTypeToGLMType(shadertype)];

    return NULL;
}

void mglGetUniformSubroutineuiv(GLMContext ctx, GLenum shadertype, GLint location, GLuint *params)
{
    Program *pptr = subroutineProgram(ctx, shadertype);
    SubroutineInfo *si;
    int stage;

    ERROR_CHECK_RETURN(params, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(pptr, GL_INVALID_OPERATION);
    ERROR_CHECK_RETURN(validShaderType(shadertype), GL_INVALID_ENUM);

    si = stageSubroutines(pptr, shadertype);
    stage = glShaderTypeToGLMType(shadertype);

    // a stage the program does not have
    ERROR_CHECK_RETURN(pptr->stage_src[stage], GL_INVALID_OPERATION);

    ERROR_CHECK_RETURN(si && location >= 0 &&
                       (GLuint)location < subroutineLocationCount(si), GL_INVALID_VALUE);

    params[0] = pptr->subroutine_values[stage]
              ? pptr->subroutine_values[stage][location] : 0;
}

void mglUniformSubroutinesuiv(GLMContext ctx, GLenum shadertype, GLsizei count, const GLuint *indices)
{
    Program *pptr = subroutineProgram(ctx, shadertype);
    SubroutineInfo *si;
    int stage;
    GLuint locations;

    ERROR_CHECK_RETURN(count >= 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(pptr, GL_INVALID_OPERATION);
    ERROR_CHECK_RETURN(validShaderType(shadertype), GL_INVALID_ENUM);

    si = stageSubroutines(pptr, shadertype);
    stage = glShaderTypeToGLMType(shadertype);
    locations = si ? subroutineLocationCount(si) : 0;

    ERROR_CHECK_RETURN((GLuint)count == locations, GL_INVALID_VALUE);

    if (count == 0)
        return;

    ERROR_CHECK_RETURN(indices, GL_INVALID_VALUE);

    // a location no uniform uses only has to be under GL_ACTIVE_SUBROUTINES
    for (GLsizei i = 0; i < count; i++)
    {
        GLuint element = 0;
        bool used = subroutineUniformAt(si, (GLuint)i, &element) >= 0;

        ERROR_CHECK_RETURN(mglSubroutineSlot(si, indices[i]) >= 0 || (!used && indices[i] < si->fn_count),
                           GL_INVALID_VALUE);
    }

    // each function has to be one of the uniform's own subroutine type
    for (GLsizei i = 0; i < count; i++)
    {
        GLuint element = 0;
        int u = subroutineUniformAt(si, (GLuint)i, &element);

        ERROR_CHECK_RETURN(u < 0 || !si->uniform_type || !si->fn_types ||
                           mglSubroutineCompatible(si, (GLuint)u, (GLuint)mglSubroutineSlot(si, indices[i])),
                           GL_INVALID_OPERATION);
    }

    if (pptr->subroutine_values[stage] == NULL)
    {
        pptr->subroutine_values[stage] = (GLuint *)calloc(locations, sizeof(GLuint));

        ERROR_CHECK_RETURN(pptr->subroutine_values[stage], GL_OUT_OF_MEMORY);
    }

    for (GLsizei i = 0; i < count; i++)
        pptr->subroutine_values[stage][i] = indices[i];

    mglWriteSubroutineSelectors(ctx, pptr, si, stage, pptr->subroutine_values[stage], (GLuint)count);
}

// GL 4.6 section 7.9: linking a program, or making it current, sets every
// subroutine uniform to some compatible function. Each gets the first one.
void mglResetSubroutines(GLMContext ctx, Program *pptr)
{
    for (int stage = 0; stage < _MAX_SHADER_TYPES; stage++)
    {
        SubroutineInfo *si = &pptr->subroutines[stage];
        GLuint n = si->uniform_count ? subroutineLocationCount(si) : 0;

        if (n == 0)
            continue;

        if (pptr->subroutine_values[stage] == NULL)
            pptr->subroutine_values[stage] = (GLuint *)calloc(n, sizeof(GLuint));

        if (pptr->subroutine_values[stage] == NULL)
            continue;

        for (GLuint i = 0; i < n; i++)
        {
            GLuint element = 0;
            int u = subroutineUniformAt(si, i, &element);

            for (GLuint f = 0; u >= 0 && f < si->fn_count; f++)
                if (!si->uniform_type || !si->fn_types || mglSubroutineCompatible(si, (GLuint)u, f))
                {
                    pptr->subroutine_values[stage][i] = si->fn_index ? si->fn_index[f] : f;
                    break;
                }
        }

        mglWriteSubroutineSelectors(ctx, pptr, si, stage, pptr->subroutine_values[stage], n);
    }
}

// Writes each selection into the selector uniform the rewrite gave the stage.
// `to` may be another program built from the same stage, such as the one a
// pipeline draws with.
void mglWriteSubroutineSelectors(GLMContext ctx, Program *to, const SubroutineInfo *si, int stage,
                                 const GLuint *values, GLuint count)
{
    for (GLuint i = 0; si && values && i < count; i++)
    {
        GLuint element = 0;
        int u = subroutineUniformAt(si, i, &element);
        char sel[128];
        GLint loc;

        if (u < 0)
            continue;

        snprintf(sel, sizeof(sel), "%s%s%d", si->uniform_names[u], MGL_SUBROUTINE_SUFFIX, stage);

        // through the struct, never by its name, which after a relink in
        // another context names the struct that replaced it
        loc = mglUniformLocationOf(to, sel);

        if (loc >= 0)
        {
            GLint v = (GLint)values[i];

            ctx->uniform_setter = 0;
            programUniformWrite(ctx, to, loc + (GLint)element, &v, sizeof(GLint));
        }
    }
}

/* ---------- program interface query ---------- */

GLuint mglGetUniformBlockIndex(GLMContext ctx, GLuint program, const GLchar *uniformBlockName);
void mglGetActiveUniformBlockiv(GLMContext ctx, GLuint program, GLuint uniformBlockIndex, GLenum pname, GLint *params);
GLboolean isShader(GLMContext ctx, GLuint shader);

// the six subroutine interfaces, and the stage each belongs to
static GLenum subroutineStage(GLenum iface, bool *uniforms)
{
    *uniforms = false;

    switch (iface)
    {
        case GL_VERTEX_SUBROUTINE_UNIFORM:          *uniforms = true; // fall through
        case GL_VERTEX_SUBROUTINE:                  return GL_VERTEX_SHADER;
        case GL_TESS_CONTROL_SUBROUTINE_UNIFORM:    *uniforms = true; // fall through
        case GL_TESS_CONTROL_SUBROUTINE:            return GL_TESS_CONTROL_SHADER;
        case GL_TESS_EVALUATION_SUBROUTINE_UNIFORM: *uniforms = true; // fall through
        case GL_TESS_EVALUATION_SUBROUTINE:         return GL_TESS_EVALUATION_SHADER;
        case GL_GEOMETRY_SUBROUTINE_UNIFORM:        *uniforms = true; // fall through
        case GL_GEOMETRY_SUBROUTINE:                return GL_GEOMETRY_SHADER;
        case GL_FRAGMENT_SUBROUTINE_UNIFORM:        *uniforms = true; // fall through
        case GL_FRAGMENT_SUBROUTINE:                return GL_FRAGMENT_SHADER;
        case GL_COMPUTE_SUBROUTINE_UNIFORM:         *uniforms = true; // fall through
        case GL_COMPUTE_SUBROUTINE:                 return GL_COMPUTE_SHADER;
    }

    return 0;
}

static int tableKind(GLenum iface)
{
    switch (iface)
    {
        case GL_UNIFORM:                return MGL_RES_UNIFORM;
        case GL_UNIFORM_BLOCK:          return MGL_RES_UNIFORM_BLOCK;
        case GL_PROGRAM_INPUT:          return MGL_RES_PROGRAM_INPUT;
        case GL_PROGRAM_OUTPUT:         return MGL_RES_PROGRAM_OUTPUT;
        case GL_BUFFER_VARIABLE:        return MGL_RES_BUFFER_VARIABLE;
        case GL_SHADER_STORAGE_BLOCK:   return MGL_RES_STORAGE_BLOCK;
        case GL_ATOMIC_COUNTER_BUFFER:  return MGL_RES_ATOMIC_BUFFER;
    }

    return -1;
}

static bool knownInterface(GLenum iface)
{
    bool u;

    return tableKind(iface) >= 0 || subroutineStage(iface, &u) != 0 ||
           iface == GL_TRANSFORM_FEEDBACK_VARYING || iface == GL_TRANSFORM_FEEDBACK_BUFFER;
}

// One resource as the queries see it, whatever list it came from.
typedef struct {
    const char  *name;
    char         name_buf[256];
    MglResource  res;
    GLint        compatible;        // subroutine uniforms
    GLint        xfb_buffer;        // transform feedback varyings
    GLint        xfb_stride;        // transform feedback buffers
    GLint        members[64];       // transform feedback buffers
} PiqItem;

// a shader that lays out its own capture lists its own varyings
static bool xfbFromShader(Program *p)
{
    return p->resources.count[MGL_RES_XFB_BUFFER] > 0;
}

static MglResource *shaderXfbVarying(Program *p, GLint index)
{
    for (GLint v = 0; v < p->resources.count[MGL_RES_CAPTURE_SOURCE]; v++)
    {
        MglResource *r = &p->resources.list[MGL_RES_CAPTURE_SOURCE][v];

        if (r->xfb_offset >= 0 && index-- == 0)
            return r;
    }

    return NULL;
}

static GLint shaderXfbVaryingCount(Program *p)
{
    GLint n = 0;

    while (shaderXfbVarying(p, n))
        n++;

    return n;
}

// the recorded buffers the last link's API varyings fill: one, one each, or
// one more per gl_NextBuffer
static GLint apiXfbBufferCount(Program *p)
{
    GLint n = p->linked_xfb_count > 0 ? 1 : 0;

    for (GLint v = 1; v < p->linked_xfb_count; v++)
        if (p->linked_xfb_mode == GL_SEPARATE_ATTRIBS || !strcmp(p->linked_xfb_varyings[v - 1], "gl_NextBuffer"))
            n++;

    return n;
}

static bool xfbSpecial(const char *name, GLint *skip)
{
    if (!strcmp(name, "gl_NextBuffer"))
    {
        *skip = 0;
        return true;
    }

    if (!strncmp(name, "gl_SkipComponents", 17) && name[17] >= '1' && name[17] <= '4' && !name[18])
    {
        *skip = name[17] - '0';
        return true;
    }

    return false;
}

static GLint glTypeComponents(GLenum type)
{
    switch (type)
    {
        case GL_FLOAT: case GL_INT: case GL_UNSIGNED_INT: case GL_BOOL: return 1;
        case GL_FLOAT_VEC2: case GL_INT_VEC2: case GL_UNSIGNED_INT_VEC2: case GL_BOOL_VEC2: return 2;
        case GL_FLOAT_VEC3: case GL_INT_VEC3: case GL_UNSIGNED_INT_VEC3: case GL_BOOL_VEC3: return 3;
        case GL_FLOAT_VEC4: case GL_INT_VEC4: case GL_UNSIGNED_INT_VEC4: case GL_BOOL_VEC4: return 4;
        case GL_FLOAT_MAT2: return 4;
        case GL_FLOAT_MAT3: return 9;
        case GL_FLOAT_MAT4: return 16;
        case GL_FLOAT_MAT2x3: case GL_FLOAT_MAT3x2: return 6;
        case GL_FLOAT_MAT2x4: case GL_FLOAT_MAT4x2: return 8;
        case GL_FLOAT_MAT3x4: case GL_FLOAT_MAT4x3: return 12;
        case GL_DOUBLE: return 2;
        case GL_DOUBLE_VEC2: return 4;
        case GL_DOUBLE_VEC3: return 6;
        case GL_DOUBLE_VEC4: return 8;
        // a double takes two of the 4-byte units these count
        case GL_DOUBLE_MAT2: return 8;
        case GL_DOUBLE_MAT3: return 18;
        case GL_DOUBLE_MAT4: return 32;
        case GL_DOUBLE_MAT2x3: case GL_DOUBLE_MAT3x2: return 12;
        case GL_DOUBLE_MAT2x4: case GL_DOUBLE_MAT4x2: return 16;
        case GL_DOUBLE_MAT3x4: case GL_DOUBLE_MAT4x3: return 24;
    }

    return 1;
}

// "name[3]" -> base "name", element 3. GL allows only plain decimal inside
// the brackets: no spaces, no sign, no leading zero.
static bool splitElement(const char *name, char *base, size_t base_len, GLint *element)
{
    size_t n = strlen(name);

    *element = -1;

    if (n < 4 || name[n - 1] != ']')
    {
        snprintf(base, base_len, "%s", name);
        return true;
    }

    const char *open = strrchr(name, '[');

    if (open == NULL || open[1] == ']')
        return false;

    for (const char *d = open + 1; d < name + n - 1; d++)
        if (*d < '0' || *d > '9')
            return false;

    if (open[1] == '0' && open + 2 != name + n - 1)
        return false;

    *element = atoi(open + 1);
    snprintf(base, base_len, "%.*s", (int)(open - name), name);

    return true;
}

GLint mglGetFragDataIndex(GLMContext ctx, GLuint program, const GLchar *name);

static GLint piqCount(Program *p, GLenum iface)
{
    int kind = tableKind(iface);
    bool u;
    GLenum stage = subroutineStage(iface, &u);

    if (p->link_status != GL_TRUE)
        return 0;

    if (kind >= 0)
        return p->resources.count[kind];

    if (stage)
    {
        SubroutineInfo *si = stageSubroutines(p, stage);

        if (si == NULL)
            return 0;

        return (GLint)(u ? si->uniform_count : si->fn_count);
    }

    if (iface == GL_TRANSFORM_FEEDBACK_VARYING)
        return xfbFromShader(p) ? shaderXfbVaryingCount(p) : p->linked_xfb_count;

    if (iface == GL_TRANSFORM_FEEDBACK_BUFFER)
        return xfbFromShader(p) ? p->resources.count[MGL_RES_XFB_BUFFER] : apiXfbBufferCount(p);

    return 0;
}

// Fills *it with resource number index of the interface. False if there is none.
static bool piqItem(Program *p, GLenum iface, GLint index, PiqItem *it)
{
    int kind = tableKind(iface);
    bool u;
    GLenum stage = subroutineStage(iface, &u);

    memset(it, 0, sizeof(*it));
    it->res.location = -1;
    it->res.block_index = -1;
    it->res.atomic_buffer = -1;

    // a subroutine's resource index is its subroutine index, which
    // layout(index = N) can set, not where it happens to be stored
    if (stage && !u)
    {
        SubroutineInfo *si = stageSubroutines(p, stage);
        GLint slot = index < 0 ? -1 : mglSubroutineSlot(si, (GLuint)index);

        if (slot < 0)
            return false;

        it->name = si->fn_names[slot];
        return true;
    }

    if (index < 0 || index >= piqCount(p, iface))
        return false;

    if (kind >= 0)
    {
        it->res = p->resources.list[kind][index];
        it->name = it->res.name ? it->res.name : "";
        return true;
    }

    if (stage)
    {
        SubroutineInfo *si = stageSubroutines(p, stage);
        GLint size = si->uniform_array_size[index] ? (GLint)si->uniform_array_size[index] : 1;

        if (size > 1)
        {
            snprintf(it->name_buf, sizeof(it->name_buf), "%s[0]", si->uniform_names[index]);
            it->name = it->name_buf;
        }
        else
        {
            it->name = si->uniform_names[index];
        }

        it->res.array_size = size;
        it->compatible = (GLint)si->uniform_compatible[index];
        return true;
    }

    if (iface == GL_TRANSFORM_FEEDBACK_BUFFER)
    {
        GLint vars = piqCount(p, GL_TRANSFORM_FEEDBACK_VARYING);
        GLint number = xfbFromShader(p) ? p->resources.list[MGL_RES_XFB_BUFFER][index].binding : index;
        GLint end = 0;

        it->name = "";
        it->res.binding = number;

        for (GLint v = 0; v < vars; v++)
        {
            PiqItem var;

            if (!piqItem(p, GL_TRANSFORM_FEEDBACK_VARYING, v, &var) || var.xfb_buffer != index)
                continue;

            if (it->res.num_active < 64 && var.res.type != GL_NONE)
                it->members[it->res.num_active++] = v;

            if (var.res.offset >= 0)
            {
                GLint size = var.res.type == GL_NONE ? 0
                           : 4 * glTypeComponents(var.res.type) * (var.res.array_size > 0 ? var.res.array_size : 1);

                if (var.res.offset + size > end)
                    end = var.res.offset + size;
            }
        }

        // gl_SkipComponents after a buffer's last varying report no offset of
        // their own, but the room they take is still the buffer's
        if (!xfbFromShader(p) && p->linked_xfb_mode != GL_SEPARATE_ATTRIBS)
        {
            GLint seg = 0, trailing = 0, skip;

            for (GLint v = 0; v < p->linked_xfb_count; v++)
            {
                if (!strcmp(p->linked_xfb_varyings[v], "gl_NextBuffer"))
                    seg++;
                else if (seg == index)
                    trailing = xfbSpecial(p->linked_xfb_varyings[v], &skip) ? trailing + 4 * skip : 0;
            }

            end += trailing;
        }

        it->xfb_stride = xfbFromShader(p) && number < MGL_XFB_MAX_BUFFERS
                       ? p->xfb_shader_strides[number] : end;
        return true;
    }

    if (xfbFromShader(p))
    {
        MglResource *r = shaderXfbVarying(p, index);

        it->res = *r;
        it->name = r->name;
        it->res.offset = r->xfb_offset;
        it->xfb_buffer = 0;

        for (GLint b = 0; b < p->resources.count[MGL_RES_XFB_BUFFER]; b++)
            if (p->resources.list[MGL_RES_XFB_BUFFER][b].binding == (r->xfb_buffer >= 0 ? r->xfb_buffer : 0))
                it->xfb_buffer = b;

        return true;
    }

    // transform feedback: the names exactly as the last link recorded them,
    // typed from what the capturing stage writes
    {
        const char *name = p->linked_xfb_varyings[index];
        GLint skip = 0;
        GLint buffer = 0, offset = 0;

        it->name = name;

        for (GLint i = 0; i <= index; i++)
        {
            const char *vn = p->linked_xfb_varyings[i];
            GLint vskip = 0, vsize = 1;
            GLenum vtype = GL_NONE;

            if (xfbSpecial(vn, &vskip))
            {
                if (!strcmp(vn, "gl_NextBuffer"))
                {
                    if (i < index) { buffer++; offset = 0; }
                    continue;
                }

                if (i < index)
                    offset += 4 * vskip;
                continue;
            }

            if (p->linked_xfb_mode == GL_SEPARATE_ATTRIBS && i > 0)
            {
                buffer = i;
                offset = 0;
            }

            char base[256];
            GLint element;
            MglResource *src = NULL;

            if (splitElement(vn, base, sizeof(base), &element))
            {
                for (GLint r = 0; r < p->resources.count[MGL_RES_CAPTURE_SOURCE]; r++)
                {
                    MglResource *cand = &p->resources.list[MGL_RES_CAPTURE_SOURCE][r];
                    char want[300];

                    snprintf(want, sizeof(want), "%s[0]", element >= 0 ? base : vn);

                    if (!strcmp(cand->name, vn) || !strcmp(cand->name, want))
                    {
                        src = cand;
                        break;
                    }
                }
            }

            if (src)
            {
                vtype = src->type;
                vsize = element >= 0 ? 1 : (src->array_size > 0 ? src->array_size : 1);
            }

            if (i == index)
            {
                it->res.type = vtype;
                it->res.array_size = vsize;
                it->res.offset = offset;
                it->xfb_buffer = buffer;
            }
            else
            {
                offset += 4 * glTypeComponents(vtype) * vsize;
            }
        }

        if (xfbSpecial(name, &skip))
        {
            it->res.type = GL_NONE;
            it->res.array_size = skip;
            it->res.offset = -1;
            it->xfb_buffer = -1;
        }

        return true;
    }
}

// glGetTransformFeedbackVarying's type and size, from the same reflection the
// program interface queries use
void mglXfbVaryingTypeSize(Program *p, GLuint index, GLenum *type, GLsizei *size)
{
    PiqItem it;
    GLint skip = 0;

    *type = GL_NONE;
    *size = 1;

    if (index >= (GLuint)p->linked_xfb_count)
        return;

    if (xfbSpecial(p->linked_xfb_varyings[index], &skip))
    {
        *size = skip ? skip : 1;
        return;
    }

    if (piqItem(p, GL_TRANSFORM_FEEDBACK_VARYING, (GLint)index, &it))
    {
        *type = it.res.type;
        *size = it.res.array_size > 0 ? it.res.array_size : 1;
    }
}

// The resource a name picks out. "a" finds "a[0]", and a block array's plain
// name finds its first element.
static GLint piqFind(Program *p, GLenum iface, const char *name)
{
    GLint count = piqCount(p, iface);
    char with_zero[300];
    GLint skip;

    if (iface == GL_TRANSFORM_FEEDBACK_VARYING && xfbSpecial(name, &skip))
        return -1;

    // subroutines are found by name and answered with their subroutine index
    {
        bool is_uniform;
        GLenum stage = subroutineStage(iface, &is_uniform);

        if (stage && !is_uniform)
        {
            // the kept executable's subroutines are not this link's (7.3.1)
            SubroutineInfo *si = p->link_status == GL_TRUE ? stageSubroutines(p, stage) : NULL;

            for (GLuint i = 0; si && i < si->fn_count; i++)
                if (si->fn_names[i] && !strcmp(si->fn_names[i], name))
                    return si->fn_index ? (GLint)si->fn_index[i] : (GLint)i;

            return -1;
        }
    }

    snprintf(with_zero, sizeof(with_zero), "%s[0]", name);

    for (GLint pass = 0; pass < 2; pass++)
    {
        for (GLint i = 0; i < count; i++)
        {
            PiqItem it;

            if (!piqItem(p, iface, i, &it))
                continue;

            if (!strcmp(it.name, pass ? with_zero : name))
                return i;
        }
    }

    return -1;
}

// resolve a program name the way every query here must
static Program *piqProgram(GLMContext ctx, GLuint program)
{
    Program *p = findProgram(ctx, program);

    if (p == NULL)
    {
        if (program && isShader(ctx, program))
            ERROR_RETURN_VALUE(GL_INVALID_OPERATION, NULL);

        ERROR_RETURN_VALUE(GL_INVALID_VALUE, NULL);
    }

    return p;
}

void mglGetProgramInterfaceiv(GLMContext ctx, GLuint program, GLenum programInterface, GLenum pname, GLint *params)
{
    Program *p = piqProgram(ctx, program);
    bool u;
    GLenum stage = subroutineStage(programInterface, &u);
    bool has_members = programInterface == GL_UNIFORM_BLOCK || programInterface == GL_SHADER_STORAGE_BLOCK ||
                       programInterface == GL_ATOMIC_COUNTER_BUFFER ||
                       programInterface == GL_TRANSFORM_FEEDBACK_BUFFER;
    bool nameless = programInterface == GL_ATOMIC_COUNTER_BUFFER ||
                    programInterface == GL_TRANSFORM_FEEDBACK_BUFFER;

    if (p == NULL)
        return;

    ERROR_CHECK_RETURN(knownInterface(programInterface), GL_INVALID_ENUM);
    ERROR_CHECK_RETURN(params, GL_INVALID_VALUE);

    GLint count = piqCount(p, programInterface);

    switch (pname)
    {
        case GL_ACTIVE_RESOURCES:
            *params = count;
            break;

        case GL_MAX_NAME_LENGTH:
        {
            ERROR_CHECK_RETURN(!nameless, GL_INVALID_OPERATION);

            GLint longest = 0;

            for (GLint i = 0; i < count; i++)
            {
                PiqItem it;

                if (piqItem(p, programInterface, i, &it) && (GLint)strlen(it.name) + 1 > longest)
                    longest = (GLint)strlen(it.name) + 1;
            }

            *params = longest;
            break;
        }

        case GL_MAX_NUM_ACTIVE_VARIABLES:
        {
            ERROR_CHECK_RETURN(has_members, GL_INVALID_OPERATION);

            GLint most = 0;

            for (GLint i = 0; i < count; i++)
            {
                PiqItem it;

                if (piqItem(p, programInterface, i, &it) && it.res.num_active > most)
                    most = it.res.num_active;
            }

            *params = most;
            break;
        }

        case GL_MAX_NUM_COMPATIBLE_SUBROUTINES:
        {
            ERROR_CHECK_RETURN(stage && u, GL_INVALID_OPERATION);

            GLint most = 0;

            for (GLint i = 0; i < count; i++)
            {
                PiqItem it;

                if (piqItem(p, programInterface, i, &it) && it.compatible > most)
                    most = it.compatible;
            }

            *params = most;
            break;
        }

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
    }
}

GLuint mglGetProgramResourceIndex(GLMContext ctx, GLuint program, GLenum programInterface, const GLchar *name)
{
    Program *p = piqProgram(ctx, program);

    if (p == NULL)
        return GL_INVALID_INDEX;

    ERROR_CHECK_RETURN_VALUE(knownInterface(programInterface) &&
                             programInterface != GL_ATOMIC_COUNTER_BUFFER &&
                             programInterface != GL_TRANSFORM_FEEDBACK_BUFFER,
                             GL_INVALID_ENUM, GL_INVALID_INDEX);

    if (name == NULL || name[0] == 0)
        return GL_INVALID_INDEX;

    GLint idx = piqFind(p, programInterface, name);

    return idx < 0 ? GL_INVALID_INDEX : (GLuint)idx;
}

void mglGetProgramResourceName(GLMContext ctx, GLuint program, GLenum programInterface, GLuint index, GLsizei bufSize, GLsizei *length, GLchar *name)
{
    Program *p = piqProgram(ctx, program);
    PiqItem it;

    if (p == NULL)
        return;

    ERROR_CHECK_RETURN(knownInterface(programInterface) &&
                       programInterface != GL_ATOMIC_COUNTER_BUFFER &&
                       programInterface != GL_TRANSFORM_FEEDBACK_BUFFER, GL_INVALID_ENUM);
    ERROR_CHECK_RETURN(bufSize >= 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(piqItem(p, programInterface, (GLint)index, &it), GL_INVALID_VALUE);

    if (name == NULL || bufSize == 0)
    {
        if (length)
            *length = 0;

        return;
    }

    copyResourceName(it.name, bufSize, length, name);
}

// which interfaces a property belongs to
static bool piqPropertyValid(GLenum iface, GLenum prop, bool *known)
{
    bool u;
    bool sub = subroutineStage(iface, &u) != 0;
    bool uni = iface == GL_UNIFORM, bvar = iface == GL_BUFFER_VARIABLE;
    bool io = iface == GL_PROGRAM_INPUT || iface == GL_PROGRAM_OUTPUT;
    bool blk = iface == GL_UNIFORM_BLOCK || iface == GL_SHADER_STORAGE_BLOCK;
    bool acb = iface == GL_ATOMIC_COUNTER_BUFFER, xfbv = iface == GL_TRANSFORM_FEEDBACK_VARYING;
    bool xfbb = iface == GL_TRANSFORM_FEEDBACK_BUFFER;

    *known = true;

    switch (prop)
    {
        case GL_NAME_LENGTH:                return !acb && !xfbb;
        case GL_TYPE:                       return uni || bvar || io || xfbv;
        case GL_ARRAY_SIZE:                 return uni || bvar || io || xfbv || (sub && u);
        case GL_OFFSET:                     return uni || bvar || xfbv;
        case GL_BLOCK_INDEX:
        case GL_ARRAY_STRIDE:
        case GL_MATRIX_STRIDE:
        case GL_IS_ROW_MAJOR:               return uni || bvar;
        case GL_ATOMIC_COUNTER_BUFFER_INDEX: return uni;
        case GL_BUFFER_BINDING:
        case GL_NUM_ACTIVE_VARIABLES:
        case GL_ACTIVE_VARIABLES:           return blk || acb || xfbb;
        case GL_BUFFER_DATA_SIZE:           return blk || acb;
        case GL_NUM_COMPATIBLE_SUBROUTINES:
        case GL_COMPATIBLE_SUBROUTINES:     return sub && u;
        case GL_REFERENCED_BY_VERTEX_SHADER:
        case GL_REFERENCED_BY_TESS_CONTROL_SHADER:
        case GL_REFERENCED_BY_TESS_EVALUATION_SHADER:
        case GL_REFERENCED_BY_GEOMETRY_SHADER:
        case GL_REFERENCED_BY_FRAGMENT_SHADER:
        case GL_REFERENCED_BY_COMPUTE_SHADER: return uni || bvar || io || blk || acb;
        case GL_TOP_LEVEL_ARRAY_SIZE:
        case GL_TOP_LEVEL_ARRAY_STRIDE:     return bvar;
        case GL_LOCATION:                   return uni || io || (sub && u);
        case GL_LOCATION_INDEX:             return iface == GL_PROGRAM_OUTPUT;
        case GL_IS_PER_PATCH:
        case GL_LOCATION_COMPONENT:         return io;
        case GL_TRANSFORM_FEEDBACK_BUFFER_INDEX: return xfbv;
        case GL_TRANSFORM_FEEDBACK_BUFFER_STRIDE: return xfbb;
    }

    *known = false;
    return false;
}

static GLint piqStageUses(const PiqItem *it, int stage)
{
    return (it->res.stages >> stage) & 1u;
}

GLint programResourceLocation(GLMContext ctx, GLuint program, GLenum programInterface, const GLchar *name);

void mglGetProgramResourceiv(GLMContext ctx, GLuint program, GLenum programInterface, GLuint index, GLsizei propCount, const GLenum *props, GLsizei count, GLsizei *length, GLint *params)
{
    Program *p = piqProgram(ctx, program);
    PiqItem it;
    GLsizei written = 0;
    bool u;
    GLenum sub_stage = subroutineStage(programInterface, &u);

    if (p == NULL)
        return;

    ERROR_CHECK_RETURN(knownInterface(programInterface), GL_INVALID_ENUM);
    ERROR_CHECK_RETURN(propCount > 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(count >= 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(props, GL_INVALID_VALUE);

    // an unknown property is reported ahead of a bad index
    for (GLsizei i = 0; i < propCount; i++)
    {
        bool known;

        piqPropertyValid(programInterface, props[i], &known);
        ERROR_CHECK_RETURN(known, GL_INVALID_ENUM);
    }

    ERROR_CHECK_RETURN(piqItem(p, programInterface, (GLint)index, &it), GL_INVALID_VALUE);

    for (GLsizei i = 0; i < propCount; i++)
    {
        bool known;

        ERROR_CHECK_RETURN(piqPropertyValid(programInterface, props[i], &known), GL_INVALID_OPERATION);
    }

    for (GLsizei i = 0; i < propCount && written < count; i++)
    {
        GLint v = 0;

        switch (props[i])
        {
            case GL_NAME_LENGTH:
                v = (GLint)strlen(it.name) + 1;
                break;

            case GL_TYPE:
                v = (GLint)it.res.type;
                break;

            case GL_ARRAY_SIZE:
                v = it.res.array_size;
                break;

            case GL_OFFSET:
                v = it.res.offset;
                break;

            case GL_BLOCK_INDEX:
                v = it.res.block_index;
                break;

            case GL_ARRAY_STRIDE:
                v = it.res.array_stride;
                break;

            case GL_MATRIX_STRIDE:
                v = it.res.matrix_stride;
                break;

            case GL_IS_ROW_MAJOR:
                v = it.res.row_major;
                break;

            case GL_ATOMIC_COUNTER_BUFFER_INDEX:
                v = it.res.atomic_buffer;
                break;

            case GL_BUFFER_BINDING:
                v = it.res.binding >= 0 ? it.res.binding : 0;

                // a uniform block's binding can change after the link
                if (programInterface == GL_UNIFORM_BLOCK)
                {
                    GLuint b = mglGetUniformBlockIndex(ctx, program, it.name);

                    if (b != GL_INVALID_INDEX)
                        mglGetActiveUniformBlockiv(ctx, program, b, GL_UNIFORM_BLOCK_BINDING, &v);
                }
                break;

            case GL_BUFFER_DATA_SIZE:
                v = it.res.data_size;

                if (programInterface == GL_UNIFORM_BLOCK)
                {
                    GLuint b = mglGetUniformBlockIndex(ctx, program, it.name);

                    if (b != GL_INVALID_INDEX)
                        mglGetActiveUniformBlockiv(ctx, program, b, GL_UNIFORM_BLOCK_DATA_SIZE, &v);
                }
                break;

            case GL_NUM_ACTIVE_VARIABLES:
                v = it.res.num_active;
                break;

            case GL_ACTIVE_VARIABLES:
                for (GLint m = 0; m < it.res.num_active && written < count; m++)
                    params[written++] = programInterface == GL_TRANSFORM_FEEDBACK_BUFFER
                                      ? it.members[m] : it.res.active[m];
                continue;

            case GL_TRANSFORM_FEEDBACK_BUFFER_STRIDE:
                v = it.xfb_stride;
                break;

            case GL_NUM_COMPATIBLE_SUBROUTINES:
                v = it.compatible;
                break;

            case GL_COMPATIBLE_SUBROUTINES:
            {
                SubroutineInfo *si = stageSubroutines(p, sub_stage);

                for (GLuint f = 0; si && f < si->fn_count && written < count; f++)
                    if (mglSubroutineCompatible(si, index, f))
                        params[written++] = (GLint)si->fn_index[f];
                continue;
            }

            case GL_REFERENCED_BY_VERTEX_SHADER:          v = piqStageUses(&it, _VERTEX_SHADER); break;
            case GL_REFERENCED_BY_TESS_CONTROL_SHADER:    v = piqStageUses(&it, _TESS_CONTROL_SHADER); break;
            case GL_REFERENCED_BY_TESS_EVALUATION_SHADER: v = piqStageUses(&it, _TESS_EVALUATION_SHADER); break;
            case GL_REFERENCED_BY_GEOMETRY_SHADER:        v = piqStageUses(&it, _GEOMETRY_SHADER); break;
            case GL_REFERENCED_BY_FRAGMENT_SHADER:        v = piqStageUses(&it, _FRAGMENT_SHADER); break;
            case GL_REFERENCED_BY_COMPUTE_SHADER:         v = piqStageUses(&it, _COMPUTE_SHADER); break;

            case GL_TOP_LEVEL_ARRAY_SIZE:
                v = it.res.top_level_size;
                break;

            case GL_TOP_LEVEL_ARRAY_STRIDE:
                v = it.res.top_level_stride;
                break;

            case GL_LOCATION:
                v = programResourceLocation(ctx, program, programInterface, it.name);
                break;

            case GL_LOCATION_INDEX:
            {
                // only a fragment output has a colour index
                bool fragment = (it.res.stages >> _FRAGMENT_SHADER) & 1u;

                // declared in the shader, or bound with glBindFragDataLocationIndexed
                v = (!fragment || !strncmp(it.name, "gl_", 3)) ? -1 : mglGetFragDataIndex(ctx, program, it.name);
                break;
            }

            case GL_IS_PER_PATCH:
                v = it.res.per_patch;
                break;

            case GL_LOCATION_COMPONENT:
                v = it.res.component;
                break;

            case GL_TRANSFORM_FEEDBACK_BUFFER_INDEX:
                v = it.xfb_buffer;
                break;

            default:
                v = 0;
                break;
        }

        params[written++] = v;
    }

    if (length)
        *length = written;
}

GLint mglGetAttribLocation(GLMContext ctx, GLuint program, const GLchar *name);
GLint mglGetFragDataLocation(GLMContext ctx, GLuint program, const GLchar *name);

// Whether the linker kept this uniform: only an active uniform has a
// location to give. An element's name counts as its array's.
bool mglUniformIsActive(Program *p, const char *name)
{
    char base[256];
    GLint element = -1;

    // nothing was reflected, so there is nothing to tell active from not
    if (piqCount(p, GL_UNIFORM) == 0)
        return true;

    if (piqFind(p, GL_UNIFORM, name) >= 0)
        return true;

    return splitElement(name, base, sizeof(base), &element) && element >= 0 &&
           piqFind(p, GL_UNIFORM, base) >= 0;
}

GLint programResourceLocation(GLMContext ctx, GLuint program, GLenum programInterface, const GLchar *name)
{
    Program *p = piqProgram(ctx, program);
    bool u;
    GLenum stage = subroutineStage(programInterface, &u);
    char base[256];
    GLint element;

    if (p == NULL)
        return -1;

    ERROR_CHECK_RETURN_VALUE(programInterface == GL_UNIFORM || programInterface == GL_PROGRAM_INPUT ||
                             programInterface == GL_PROGRAM_OUTPUT || (stage && u),
                             GL_INVALID_ENUM, -1);
    ERROR_CHECK_RETURN_VALUE(name, GL_INVALID_VALUE, -1);
    ERROR_CHECK_RETURN_VALUE(p->link_status == GL_TRUE, GL_INVALID_OPERATION, -1);

    if (!splitElement(name, base, sizeof(base), &element) || !strncmp(name, "gl_", 3))
        return -1;

    // subroutine uniforms count every subscript along the declared sizes
    if (stage)
        return mglGetSubroutineUniformLocation(ctx, program, stage, name);

    // the whole name, or an element of an array named with [0]
    GLint idx = piqFind(p, programInterface, name);
    PiqItem it;

    if (idx < 0 && element >= 0)
        idx = piqFind(p, programInterface, base);

    if (idx < 0 || !piqItem(p, programInterface, idx, &it))
        return -1;

    GLint at = 0;
    size_t nlen = strlen(it.name);
    bool array_name = nlen > 3 && !strcmp(it.name + nlen - 3, "[0]");

    if (element >= 0 && strcmp(it.name, name))
    {
        if (!array_name || element >= it.res.array_size)
            return -1;

        at = element;
    }

    if (programInterface == GL_UNIFORM)
    {
        if (it.res.block_index >= 0 || it.res.type == GL_UNSIGNED_INT_ATOMIC_COUNTER)
            return -1;

        return mglGetUniformLocation(ctx, program, name);
    }

    if (stage)
    {
        char whole[300];

        snprintf(whole, sizeof(whole), "%s", it.name);

        if (array_name)
            whole[nlen - 3] = 0;

        GLint loc = mglGetSubroutineUniformLocation(ctx, program, stage, whole);

        return loc < 0 ? -1 : loc + at;
    }

    // inputs and outputs: a bound or declared location, per element
    {
        char whole[300];
        GLint loc;

        snprintf(whole, sizeof(whole), "%s", it.name);

        if (array_name)
            whole[nlen - 3] = 0;

        if (programInterface == GL_PROGRAM_INPUT && ((it.res.stages >> _VERTEX_SHADER) & 1u))
            loc = mglGetAttribLocation(ctx, program, whole);
        else if (programInterface == GL_PROGRAM_OUTPUT && ((it.res.stages >> _FRAGMENT_SHADER) & 1u))
            loc = mglGetFragDataLocation(ctx, program, whole);
        else
            loc = it.res.location;

        if (loc < 0)
            loc = it.res.location;

        return loc < 0 ? -1 : loc + at;
    }
}

// The fragment colour index, which only fragment outputs have.
GLint programResourceLocationIndex(GLMContext ctx, GLuint program, GLenum programInterface, const GLchar *name)
{
    Program *p = piqProgram(ctx, program);

    if (p == NULL)
        return -1;

    ERROR_CHECK_RETURN_VALUE(programInterface == GL_PROGRAM_OUTPUT, GL_INVALID_ENUM, -1);
    ERROR_CHECK_RETURN_VALUE(name, GL_INVALID_VALUE, -1);
    ERROR_CHECK_RETURN_VALUE(p->link_status == GL_TRUE, GL_INVALID_OPERATION, -1);

    if (programResourceLocation(ctx, program, GL_PROGRAM_OUTPUT, name) < 0)
        return -1;

    char base[256];
    GLint element;
    GLint idx = piqFind(p, GL_PROGRAM_OUTPUT, name);
    PiqItem it;

    if (idx < 0 && splitElement(name, base, sizeof(base), &element))
        idx = piqFind(p, GL_PROGRAM_OUTPUT, base);

    if (idx < 0 || !piqItem(p, GL_PROGRAM_OUTPUT, idx, &it))
        return -1;

    if (!((it.res.stages >> _FRAGMENT_SHADER) & 1u))
        return -1;

    return mglGetFragDataIndex(ctx, program, name);
}

void mglGetProgramStageiv(GLMContext ctx, GLuint program, GLenum shadertype, GLenum pname, GLint *params)
{
    Program *ptr = findProgram(ctx, program);

    ERROR_CHECK_RETURN(ptr, mglProgramNameError(ctx, program));
    ERROR_CHECK_RETURN(params, GL_INVALID_VALUE);

    switch (shadertype)
    {
        case GL_VERTEX_SHADER:
        case GL_FRAGMENT_SHADER:
        case GL_GEOMETRY_SHADER:
        case GL_TESS_CONTROL_SHADER:
        case GL_TESS_EVALUATION_SHADER:
        case GL_COMPUTE_SHADER:
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
    }

    SubroutineInfo *si = stageSubroutines(ptr, shadertype);

    switch (pname)
    {
        case GL_ACTIVE_SUBROUTINES:
            *params = si ? (GLint)si->fn_count : 0;
            break;

        case GL_ACTIVE_SUBROUTINE_UNIFORMS:
            *params = si ? (GLint)si->uniform_count : 0;
            break;

        case GL_ACTIVE_SUBROUTINE_UNIFORM_LOCATIONS:
            *params = si ? (GLint)subroutineLocationCount(si) : 0;
            break;

        case GL_ACTIVE_SUBROUTINE_MAX_LENGTH:
        {
            GLint m = 0;

            for (GLuint i = 0; si && i < si->fn_count; i++)
            {
                GLint n = (GLint)strlen(si->fn_names[i]) + 1;

                if (n > m) m = n;
            }

            *params = m;
        } break;

        case GL_ACTIVE_SUBROUTINE_UNIFORM_MAX_LENGTH:
        {
            GLint m = 0;

            for (GLuint i = 0; si && i < si->uniform_count; i++)
            {
                GLint n = (GLint)strlen(si->uniform_names[i]) + 1;

                if (n > m) m = n;
            }

            *params = m;
        } break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
    }
}

// A fragment output's location and index in the executable the program
// runs, the one kept after a failed relink; for MGL's own copies of the
// program (GL 4.6 7.3). The GL commands refuse a failed link.
GLint mglFragDataLocationOf(Program *ptr, const GLchar *name)
{
    SpirvResourceList *l = &ptr->spirv_resources_list[_FRAGMENT_SHADER][SPVC_RESOURCE_TYPE_STAGE_OUTPUT];

    for (GLuint i = 0; i < l->count; i++)
        if (l->list[i].name && strcmp(l->list[i].name, name) == 0)
            return (GLint)l->list[i].location;

    return -1;
}

GLint mglGetFragDataLocation(GLMContext ctx, GLuint program, const GLchar *name)
{
    Program *ptr = findProgram(ctx, program);

    ERROR_CHECK_RETURN_VALUE(ptr, mglProgramNameError(ctx, program), -1);
    ERROR_CHECK_RETURN_VALUE(name, GL_INVALID_VALUE, -1);
    ERROR_CHECK_RETURN_VALUE(ptr->link_status == GL_TRUE, GL_INVALID_OPERATION, -1);

    return mglFragDataLocationOf(ptr, name);
}

GLint mglFragDataIndexOf(Program *ptr, const GLchar *name);

GLint mglGetFragDataIndex(GLMContext ctx, GLuint program, const GLchar *name)
{
    Program *ptr = findProgram(ctx, program);

    ERROR_CHECK_RETURN_VALUE(ptr, mglProgramNameError(ctx, program), -1);
    ERROR_CHECK_RETURN_VALUE(ptr->link_status == GL_TRUE, GL_INVALID_OPERATION, -1);

    return mglFragDataIndexOf(ptr, name);
}

GLint mglFragDataIndexOf(Program *ptr, const GLchar *name)
{
    char base[256];

    // an element of an output array has the index the whole array has
    snprintf(base, sizeof(base), "%s", name ? name : "");
    if (strchr(base, '['))
        *strchr(base, '[') = 0;
    name = base;

    if (mglFragDataLocationOf(ptr, name) < 0)
        return -1;

    // declared in the shader, or bound before the link
    Shader *fs = ptr->shader_slots[_FRAGMENT_SHADER];
    GLint declared = (fs && fs->src) ? explicitLayout(fs->src, name, "index", "out") : -1;

    if (declared >= 0)
        return declared;

    for (GLint b = 0; b < ptr->frag_bind_count; b++)
        if (!strcmp(ptr->frag_binds[b].name, name))
            return (GLint)ptr->frag_binds[b].index;

    return 0;
}

void mglBindFragDataLocationIndexed(GLMContext ctx, GLuint program, GLuint colorNumber, GLuint index, const GLchar *name);

void mglBindFragDataLocation(GLMContext ctx, GLuint program, GLuint color, const GLchar *name)
{
    mglBindFragDataLocationIndexed(ctx, program, color, 0, name);
}

void mglBindFragDataLocationIndexed(GLMContext ctx, GLuint program, GLuint colorNumber, GLuint index, const GLchar *name)
{
    Program *ptr = findProgram(ctx, program);

    ERROR_CHECK_RETURN(ptr, GL_INVALID_OPERATION);
    ERROR_CHECK_RETURN(name, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(colorNumber < ctx->state.max_color_attachments, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(index <= 1, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(strncmp(name, "gl_", 3) != 0, GL_INVALID_OPERATION);

    recordBinding(ptr->frag_binds, &ptr->frag_bind_count, name, colorNumber, index);
}

/* ---------- validation and pipeline queries ---------- */

void mglReleaseShaderCompiler(GLMContext ctx)
{
    // glslang is always linked in, so there is nothing to release
}

void mglValidateProgram(GLMContext ctx, GLuint program)
{
    Program *pptr = findProgram(ctx, program);
    bool stage_present = false;

    ERROR_CHECK_RETURN(pptr, mglProgramNameError(ctx, program));

    for (int i = 0; i < _MAX_SHADER_TYPES; i++)
        if (pptr->spirv[i].msl_str)
            stage_present = true;

    if (pptr->link_status == GL_TRUE && stage_present)
    {
        pptr->validate_status = GL_TRUE;

        return;
    }

    pptr->validate_status = GL_FALSE;

    free(pptr->log);
    pptr->log = strdup("validation failed: no linked shader stage");
}

const char *mglPipelineProblem(const ProgramPipeline *pp);

void mglValidateProgramPipeline(GLMContext ctx, GLuint pipeline)
{
    ProgramPipeline *pp = findProgramPipeline(ctx, pipeline);

    ERROR_CHECK_RETURN(pp, GL_INVALID_OPERATION);

    pp->created = GL_TRUE;
    pp->validated = mglPipelineProblem(pp) == NULL ? GL_TRUE : GL_FALSE;
}

static GLint pipelineStageName(ProgramPipeline *pp, int stage)
{
    return pp->stage_programs[stage] ? (GLint)pp->stage_programs[stage]->name : 0;
}

void mglGetProgramPipelineiv(GLMContext ctx, GLuint pipeline, GLenum pname, GLint *params)
{
    ProgramPipeline *pp = findProgramPipeline(ctx, pipeline);

    ERROR_CHECK_RETURN(pp, GL_INVALID_OPERATION);
    ERROR_CHECK_RETURN(params, GL_INVALID_VALUE);

    switch (pname)
    {
        case GL_VALIDATE_STATUS:
            *params = pp->validated;
            break;

        case GL_ACTIVE_PROGRAM:
            *params = pp->active ? (GLint)pp->active->name : 0;
            break;

        case GL_VERTEX_SHADER:
            *params = pipelineStageName(pp, _VERTEX_SHADER);
            break;

        case GL_FRAGMENT_SHADER:
            *params = pipelineStageName(pp, _FRAGMENT_SHADER);
            break;

        case GL_GEOMETRY_SHADER:
            *params = pipelineStageName(pp, _GEOMETRY_SHADER);
            break;

        case GL_TESS_CONTROL_SHADER:
            *params = pipelineStageName(pp, _TESS_CONTROL_SHADER);
            break;

        case GL_TESS_EVALUATION_SHADER:
            *params = pipelineStageName(pp, _TESS_EVALUATION_SHADER);
            break;

        case GL_COMPUTE_SHADER:
            *params = pipelineStageName(pp, _COMPUTE_SHADER);
            break;

        case GL_INFO_LOG_LENGTH:
            *params = 0;
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
    }
}

void mglActiveShaderProgram(GLMContext ctx, GLuint pipeline, GLuint program)
{
    ProgramPipeline *pp = findProgramPipeline(ctx, pipeline);
    Program *pptr;

    ERROR_CHECK_RETURN(pp, GL_INVALID_OPERATION);

    if (!pipelineStageProgram(ctx, program, false, &pptr))
        return;

    pp->created = GL_TRUE;
    setPipelineActive(ctx, pp, pptr);
}

void mglShaderStorageBlockBinding(GLMContext ctx, GLuint program, GLuint storageBlockIndex, GLuint storageBlockBinding)
{
    Program *pptr = findProgram(ctx, program);

    ERROR_CHECK_RETURN(pptr, mglProgramNameError(ctx, program));
    ERROR_CHECK_RETURN(storageBlockIndex < (GLuint)pptr->resources.count[MGL_RES_STORAGE_BLOCK], GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(storageBlockBinding < STATE_VAR(max_shader_storage_buffer_bindings) &&
                       storageBlockBinding < MAX_SHADER_STORAGE_BUFFER_BINDINGS, GL_INVALID_VALUE);

    MglResource *blk = &pptr->resources.list[MGL_RES_STORAGE_BLOCK][storageBlockIndex];
    char base[256];
    GLint element = -1;
    const char *open = strrchr(blk->name, '[');

    blk->binding = (GLint)storageBlockBinding;

    if (open)
    {
        element = atoi(open + 1);
        snprintf(base, sizeof(base), "%.*s", (int)(open - blk->name), blk->name);
    }
    else
    {
        snprintf(base, sizeof(base), "%s", blk->name);
    }

    // the stages' own lists are what the draw binds from
    for (int stage = 0; stage < _MAX_SHADER_TYPES; stage++)
    {
        SpirvResourceList *l = &pptr->spirv_resources_list[stage][SPVC_RESOURCE_TYPE_STORAGE_BUFFER];

        for (GLuint i = 0; i < l->count; i++)
        {
            SpirvResource *r = &l->list[i];

            if (r->name == NULL || strcmp(r->name, base))
                continue;

            if (element >= 0 && r->element_binding && element < r->array_size)
                r->element_binding[element] = storageBlockBinding;
            else
                r->binding = storageBlockBinding;
        }
    }

    // bindings are read at draw time, as for glUniformBlockBinding: the
    // Metal functions stay as they are, which other contexts may be drawing
    // with
    pptr->maps_serial = mglNextMapsSerial();
    ctx->state.dirty_bits |= DIRTY_BUFFER_BASE_STATE;
}

// A link or block-binding change gets a number no other has had, so a context
// whose buffer maps were built before it, from any program, sees it at its
// next draw.
GLuint mglNextMapsSerial(void)
{
    static GLuint serial;

    return __atomic_add_fetch(&serial, 1, __ATOMIC_RELAXED);
}

void mglGetActiveAtomicCounterBufferiv(GLMContext ctx, GLuint program, GLuint bufferIndex, GLenum pname, GLint *params)
{
    Program *pptr = findProgram(ctx, program);

    ERROR_CHECK_RETURN(pptr, mglProgramNameError(ctx, program));
    ERROR_CHECK_RETURN(bufferIndex < (GLuint)pptr->resources.count[MGL_RES_ATOMIC_BUFFER], GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(params, GL_INVALID_VALUE);

    MglResource *b = &pptr->resources.list[MGL_RES_ATOMIC_BUFFER][bufferIndex];

    switch (pname)
    {
        case GL_ATOMIC_COUNTER_BUFFER_BINDING:      *params = b->binding; break;
        case GL_ATOMIC_COUNTER_BUFFER_DATA_SIZE:    *params = b->data_size; break;
        case GL_ATOMIC_COUNTER_BUFFER_ACTIVE_ATOMIC_COUNTERS: *params = b->num_active; break;

        case GL_ATOMIC_COUNTER_BUFFER_ACTIVE_ATOMIC_COUNTER_INDICES:
            for (GLint i = 0; i < b->num_active; i++)
                params[i] = b->active[i];
            break;

        case GL_ATOMIC_COUNTER_BUFFER_REFERENCED_BY_VERTEX_SHADER:
            *params = (b->stages >> _VERTEX_SHADER) & 1; break;
        case GL_ATOMIC_COUNTER_BUFFER_REFERENCED_BY_TESS_CONTROL_SHADER:
            *params = (b->stages >> _TESS_CONTROL_SHADER) & 1; break;
        case GL_ATOMIC_COUNTER_BUFFER_REFERENCED_BY_TESS_EVALUATION_SHADER:
            *params = (b->stages >> _TESS_EVALUATION_SHADER) & 1; break;
        case GL_ATOMIC_COUNTER_BUFFER_REFERENCED_BY_GEOMETRY_SHADER:
            *params = (b->stages >> _GEOMETRY_SHADER) & 1; break;
        case GL_ATOMIC_COUNTER_BUFFER_REFERENCED_BY_FRAGMENT_SHADER:
            *params = (b->stages >> _FRAGMENT_SHADER) & 1; break;
        case GL_ATOMIC_COUNTER_BUFFER_REFERENCED_BY_COMPUTE_SHADER:
            *params = (b->stages >> _COMPUTE_SHADER) & 1; break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
    }
}

/* ---------- program binaries ---------- */

void mglProgramParameteri(GLMContext ctx, GLuint program, GLenum pname, GLint value)
{
    Program *pptr = findProgram(ctx, program);

    ERROR_CHECK_RETURN(pptr, mglProgramNameError(ctx, program));
    ERROR_CHECK_RETURN(value == GL_TRUE || value == GL_FALSE, GL_INVALID_VALUE);

    switch (pname)
    {
        case GL_PROGRAM_SEPARABLE:
            pptr->separable = (GLboolean)value;
            break;

        case GL_PROGRAM_BINARY_RETRIEVABLE_HINT:
            pptr->binary_retrievable_hint = (GLboolean)value;
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
    }
}

void mglGetProgramBinary(GLMContext ctx, GLuint program, GLsizei bufSize, GLsizei *length, GLenum *binaryFormat, void *binary)
{
    Program *pptr = findProgram(ctx, program);

    ERROR_CHECK_RETURN(pptr, mglProgramNameError(ctx, program));
    ERROR_CHECK_RETURN(bufSize >= 0, GL_INVALID_VALUE);

    if (length)
        *length = 0;

    // MGL exposes no binary formats, so there is nothing to hand back
    ERROR_RETURN(GL_INVALID_OPERATION);
}

void mglProgramBinary(GLMContext ctx, GLuint program, GLenum binaryFormat, const void *binary, GLsizei length)
{
    Program *pptr = findProgram(ctx, program);

    ERROR_CHECK_RETURN(pptr, mglProgramNameError(ctx, program));
    ERROR_CHECK_RETURN(length >= 0, GL_INVALID_VALUE);
    // as LinkProgram (13.3.2), and before it is marked unlinked
    ERROR_CHECK_RETURN(__atomic_load_n(&pptr->xfb_users, __ATOMIC_ACQUIRE) == 0, GL_INVALID_OPERATION);

    // the spec wants the program marked unlinked before the error
    pptr->link_status = GL_FALSE;

    ERROR_RETURN(GL_INVALID_ENUM);
}

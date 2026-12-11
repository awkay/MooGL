/*
 * transform_feedback.c
 * MGL
 *
 * Object model, bindings and queries, and the draws that replay what a
 * feedback object captured.
 */

#include <string.h>
#include <stdlib.h>

#include "glm_context.h"

Buffer *findBuffer(GLMContext ctx, GLuint buffer);
Program *findProgram(GLMContext ctx, GLuint program);
bool validate_vao(GLMContext ctx, bool uses_elements);
bool validate_program(GLMContext ctx, GLenum mode);
bool mglNoProgramToDrawWith(GLMContext ctx);
#include "buffers.h"
#include "programs.h"

void mglNoteCopiedWritable(GLMContext ctx, Buffer *ptr);

TransformFeedback *findTransformFeedback(GLMContext ctx, GLuint name);

// 0 means whatever is bound
static TransformFeedback *xfbForName(GLMContext ctx, GLuint xfb)
{
    if (xfb == 0)
        return ctx->state.transform_feedback;

    return findTransformFeedback(ctx, xfb);
}

static GLboolean isPrimitiveMode(GLenum mode)
{
    switch (mode)
    {
        case GL_POINTS:
        case GL_LINES:
        case GL_LINE_LOOP:
        case GL_LINE_STRIP:
        case GL_TRIANGLES:
        case GL_TRIANGLE_STRIP:
        case GL_TRIANGLE_FAN:
        case GL_LINES_ADJACENCY:
        case GL_LINE_STRIP_ADJACENCY:
        case GL_TRIANGLES_ADJACENCY:
        case GL_TRIANGLE_STRIP_ADJACENCY:
        case GL_PATCHES:
            return GL_TRUE;
    }

    return GL_FALSE;
}

void mglTransformFeedbackVaryings(GLMContext ctx, GLuint program, GLsizei count, const GLchar *const*varyings, GLenum bufferMode)
{
    Program *prog = findProgram(ctx, program);
    char **names = NULL;

    ERROR_CHECK_RETURN(prog, mglProgramNameError(ctx, program));
    ERROR_CHECK_RETURN(count >= 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(count == 0 || varyings, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(bufferMode == GL_INTERLEAVED_ATTRIBS ||
                       bufferMode == GL_SEPARATE_ATTRIBS, GL_INVALID_ENUM);
    ERROR_CHECK_RETURN(bufferMode != GL_SEPARATE_ATTRIBS || count <= MAX_TF_BUFFERS, GL_INVALID_VALUE);

    // one gl_NextBuffer fewer than there are buffers to move on to
    {
        GLsizei next = 0;

        for (GLsizei i = 0; i < count; i++)
            next += varyings[i] && !strcmp(varyings[i], "gl_NextBuffer");

        ERROR_CHECK_RETURN(next < MAX_TF_BUFFERS, GL_INVALID_OPERATION);
    }

    // the special names only mean something when the varyings share buffers
    for (GLsizei i = 0; bufferMode == GL_SEPARATE_ATTRIBS && i < count; i++)
        ERROR_CHECK_RETURN(!varyings[i] || (strcmp(varyings[i], "gl_NextBuffer") &&
                                            strncmp(varyings[i], "gl_SkipComponents", 17)),
                           GL_INVALID_OPERATION);

    if (count > 0)
    {
        names = (char **)calloc((size_t)count, sizeof(char *));
        ERROR_CHECK_RETURN(names, GL_OUT_OF_MEMORY);

        for (GLsizei i = 0; i < count; i++)
        {
            // the caller may free its strings the moment this returns
            names[i] = varyings[i] ? strdup(varyings[i]) : NULL;

            if (names[i] == NULL)
            {
                while (i > 0)
                    free(names[--i]);

                free(names);

                ERROR_RETURN(GL_OUT_OF_MEMORY);
            }
        }
    }

    // GL 4.6 section 11.1.2.1: these belong to the program object and do not
    // take effect until it is linked again. MGL used to hang them on whatever
    // transform feedback object happened to be bound, so a program that set
    // its varyings before binding one lost them.
    for (GLsizei i = 0; i < prog->xfb_varying_count; i++)
        free(prog->xfb_varyings[i]);

    free(prog->xfb_varyings);

    prog->xfb_varyings = names;
    prog->xfb_varying_count = count;
    prog->xfb_buffer_mode = bufferMode;
}

void mglXfbVaryingTypeSize(Program *p, GLuint index, GLenum *type, GLsizei *size);

void mglGetTransformFeedbackVarying(GLMContext ctx, GLuint program, GLuint index, GLsizei bufSize, GLsizei *length, GLsizei *size, GLenum *type, GLchar *name)
{
    Program *prog = findProgram(ctx, program);
    GLsizei n;

    ERROR_CHECK_RETURN(prog, mglProgramNameError(ctx, program));
    ERROR_CHECK_RETURN(bufSize >= 0, GL_INVALID_VALUE);
    // the varyings of the last link, not those set for the next one
    ERROR_CHECK_RETURN(index < (GLuint)prog->linked_xfb_count, GL_INVALID_VALUE);

    {
        GLenum t;
        GLsizei s;

        mglXfbVaryingTypeSize(prog, index, &t, &s);

        if (size)
            *size = s;

        if (type)
            *type = t;
    }

    if (length)
        *length = 0;

    if (name == NULL || bufSize == 0)
        return;

    n = (GLsizei)strlen(prog->linked_xfb_varyings[index]);

    if (n > bufSize - 1)
        n = bufSize - 1;

    memcpy(name, prog->linked_xfb_varyings[index], (size_t)n);
    name[n] = '\0';

    if (length)
        *length = n;
}

static void bindXfbBuffer(GLMContext ctx, GLuint xfb, GLuint index, GLuint buffer,
                          GLintptr offset, GLsizeiptr size, bool ranged)
{
    TransformFeedback *t = findTransformFeedback(ctx, xfb);
    Buffer *buf;

    ERROR_CHECK_RETURN(t, GL_INVALID_OPERATION);
    ERROR_CHECK_RETURN(index < MAX_TF_BUFFERS, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(t->active == GL_FALSE, GL_INVALID_OPERATION);

    if (buffer == 0)
    {
        memset(&t->buffers[index], 0, sizeof(BufferBaseTarget));

        if (t == ctx->state.transform_feedback)
            ctx->state.buffer_base[_TRANSFORM_FEEDBACK_BUFFER].buffers[index] = t->buffers[index];

        return;
    }

    buf = findBuffer(ctx, buffer);
    ERROR_CHECK_RETURN(buf, GL_INVALID_OPERATION);

    if (ranged)
    {
        ERROR_CHECK_RETURN(offset >= 0, GL_INVALID_VALUE);
        ERROR_CHECK_RETURN(size > 0, GL_INVALID_VALUE);
        ERROR_CHECK_RETURN((offset & 3) == 0, GL_INVALID_VALUE);
        ERROR_CHECK_RETURN(offset + size <= (GLintptr)buf->size, GL_INVALID_VALUE);
    }
    else
    {
        offset = 0;
        size = 0;
    }

    t->buffers[index].buffer = buffer;
    t->buffers[index].offset = offset;
    t->buffers[index].size = size;
    t->buffers[index].buf = buf;
    buf->data.gpu_written = buf->data.shader_bound = buf->data.writable_bound = GL_TRUE;
    __atomic_store_n(&ctx->cpu_lag_epoch, UINT64_MAX, __ATOMIC_RELAXED);
    mglNoteCopiedWritable(ctx, buf);
    t->buffers[index].whole = ranged ? GL_FALSE : GL_TRUE;

    // the bound object's bindings are the ones glGetIntegeri_v reads
    if (t == ctx->state.transform_feedback)
    {
        ctx->state.buffer_base[_TRANSFORM_FEEDBACK_BUFFER].buffers[index] = t->buffers[index];
        ctx->state.dirty_bits |= DIRTY_BUFFER_BASE_STATE;
    }
}

void mglTransformFeedbackBufferBase(GLMContext ctx, GLuint xfb, GLuint index, GLuint buffer)
{
    bindXfbBuffer(ctx, xfb, index, buffer, 0, 0, false);
}

void mglTransformFeedbackBufferRange(GLMContext ctx, GLuint xfb, GLuint index, GLuint buffer, GLintptr offset, GLsizeiptr size)
{
    bindXfbBuffer(ctx, xfb, index, buffer, offset, size, true);
}

void mglGetTransformFeedbackiv(GLMContext ctx, GLuint xfb, GLenum pname, GLint *param)
{
    TransformFeedback *t = xfbForName(ctx, xfb);

    ERROR_CHECK_RETURN(t, GL_INVALID_OPERATION);
    ERROR_CHECK_RETURN(param, GL_INVALID_VALUE);

    switch (pname)
    {
        case GL_TRANSFORM_FEEDBACK_PAUSED:
            *param = t->paused;
            break;

        case GL_TRANSFORM_FEEDBACK_ACTIVE:
            *param = t->active;
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
    }
}

void mglGetTransformFeedbacki_v(GLMContext ctx, GLuint xfb, GLenum pname, GLuint index, GLint *param)
{
    TransformFeedback *t = xfbForName(ctx, xfb);

    ERROR_CHECK_RETURN(t, GL_INVALID_OPERATION);
    ERROR_CHECK_RETURN(index < MAX_TF_BUFFERS, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(param, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(pname == GL_TRANSFORM_FEEDBACK_BUFFER_BINDING, GL_INVALID_ENUM);

    *param = (GLint)t->buffers[index].buffer;
}

void mglGetTransformFeedbacki64_v(GLMContext ctx, GLuint xfb, GLenum pname, GLuint index, GLint64 *param)
{
    TransformFeedback *t = xfbForName(ctx, xfb);

    ERROR_CHECK_RETURN(t, GL_INVALID_OPERATION);
    ERROR_CHECK_RETURN(index < MAX_TF_BUFFERS, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(param, GL_INVALID_VALUE);

    switch (pname)
    {
        case GL_TRANSFORM_FEEDBACK_BUFFER_START:
            *param = (GLint64)t->buffers[index].offset;
            break;

        case GL_TRANSFORM_FEEDBACK_BUFFER_SIZE:
            *param = (GLint64)t->buffers[index].size;
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
    }
}

static void drawTransformFeedbackCommon(GLMContext ctx, GLenum mode, GLuint id, GLuint stream, GLsizei instancecount)
{
    TransformFeedback *t;

    ERROR_CHECK_RETURN(isPrimitiveMode(mode), GL_INVALID_ENUM);
    ERROR_CHECK_RETURN(instancecount >= 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(stream < MAX_TF_BUFFERS, GL_INVALID_VALUE);

    t = findTransformFeedback(ctx, id);

    ERROR_CHECK_RETURN(t && (t->created || id == 0), GL_INVALID_VALUE);

    // GL 4.6 section 10.5: the object has to have finished a capture at least
    // once, and it draws as many vertices as that capture came to. Being
    // active again right now is allowed, and is what a feedback loop does.
    ERROR_CHECK_RETURN(t->ever_ended, GL_INVALID_OPERATION);

    // checked whether or not there is anything to draw
    ERROR_CHECK_RETURN(validate_vao(ctx, false), GL_INVALID_OPERATION);
    ERROR_CHECK_RETURN(validate_program(ctx, mode), GL_INVALID_OPERATION);

    // a stream other than zero comes from a geometry stage, and is points
    GLsizei count = (GLsizei)(stream == 0 ? t->vertices_captured : t->stream_captured[stream & 3]);

    if (count == 0 || instancecount == 0)
        return;

    if (mglConditionalRenderSkips(ctx) || mglNoProgramToDrawWith(ctx))
        return;

    ctx->state.draw_indexed = GL_FALSE;
    mglSyncCPUReadsForDraw(ctx, mode, 0, NULL, 0);
    ctx->mtl_funcs.mtlDrawArraysInstanced(ctx, mode, 0, count, instancecount);
    mglBusyNoteDraw(ctx, &(MGLDrawUse){ .mode = mode, .opaque = true });
}

void mglDrawTransformFeedback(GLMContext ctx, GLenum mode, GLuint id)
{
    drawTransformFeedbackCommon(ctx, mode, id, 0, 1);
}

void mglDrawTransformFeedbackInstanced(GLMContext ctx, GLenum mode, GLuint id, GLsizei instancecount)
{
    drawTransformFeedbackCommon(ctx, mode, id, 0, instancecount);
}

void mglDrawTransformFeedbackStream(GLMContext ctx, GLenum mode, GLuint id, GLuint stream)
{
    drawTransformFeedbackCommon(ctx, mode, id, stream, 1);
}

void mglDrawTransformFeedbackStreamInstanced(GLMContext ctx, GLenum mode, GLuint id, GLuint stream, GLsizei instancecount)
{
    drawTransformFeedbackCommon(ctx, mode, id, stream, instancecount);
}

// Feedback writes its buffers in command order, so a draw after End or Pause
// reads them with no barrier (§13.3). An RGB32 buffer texture's copy is taken
// by the CPU, so before it can be made again the capture has to have landed.
// Nothing to do unless a capture buffer is the source of such a copy.
void mglCapturedIntoCopiedBuffers(GLMContext ctx)
{
    TransformFeedback *xfb = ctx->state.transform_feedback;
    Buffer *copied[MAX_TF_BUFFERS];
    int n = 0;

    if (xfb == NULL)
        return;

    for (int b = 0; b < MAX_TF_BUFFERS; b++)
    {
        Buffer *buf = xfb->buffers[b].buf ? xfb->buffers[b].buf :
                      ctx->state.buffer_base[_TRANSFORM_FEEDBACK_BUFFER].buffers[b].buf;

        if (buf && buf->data.texture_copied)
            copied[n++] = buf;
    }

    if (n == 0)
        return;

    ctx->mtl_funcs.mtlFlush(ctx, true);

    for (int i = 0; i < n; i++)
    {
        copied[i]->data.version++;
        mglBufferContentsChanged(ctx, copied[i]);
    }
}

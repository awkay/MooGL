/*
 * harness.c
 * MGL
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "harness.h"
#include "MGLContext.h"

extern void *CppCreateMGLRendererHeadless(void *glm_ctx);

static GLMContext g_ctx = NULL;
static int g_ready = 0;

int mgl_harness_init(void)
{
    if (g_ready)
        return 1;

    // tests trigger errors on purpose; set MGL_LOG_LEVEL to see them
    if (!getenv("MGL_LOG_LEVEL"))
        setenv("MGL_LOG_LEVEL", "0", 1);

    g_ctx = createGLMContext(GL_BGRA, GL_UNSIGNED_INT_8_8_8_8_REV,
                             GL_DEPTH_COMPONENT, GL_FLOAT,
                             GL_STENCIL_INDEX8, GL_UNSIGNED_BYTE);
    if (!g_ctx)
    {
        fprintf(stderr, "harness: createGLMContext failed\n");
        return 0;
    }

    MGLsetCurrentContext(g_ctx);

    if (!CppCreateMGLRendererHeadless(g_ctx))
    {
        fprintf(stderr, "harness: headless renderer failed\n");
        return 0;
    }

    g_ready = 1;

    return 1;
}

void mgl_harness_shutdown(void)
{
    g_ready = 0;
    g_ctx = NULL;
}

void mgl_harness_reset(void)
{
    if (!g_ready) return;

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glUseProgram(0);
    glActiveTexture(GL_TEXTURE0);
    glBindVertexArray(0);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0);

    glDisable(GL_DEPTH_TEST);
    glDisable(GL_STENCIL_TEST);
    glDisable(GL_BLEND);
    glDisable(GL_CULL_FACE);
    glDisable(GL_SCISSOR_TEST);

    glBlendFunc(GL_ONE, GL_ZERO);
    glBlendEquation(GL_FUNC_ADD);
    glBlendColor(0.0f, 0.0f, 0.0f, 0.0f);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glDepthMask(GL_TRUE);
    glDepthFunc(GL_LESS);
    glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
    glClearDepth(1.0);
    glClearStencil(0);
    glStencilMask(0xFFFFFFFFu);
    glStencilFunc(GL_ALWAYS, 0, 0xFFFFFFFFu);
    glStencilOp(GL_KEEP, GL_KEEP, GL_KEEP);
    glFrontFace(GL_CCW);
    glClipControl(GL_LOWER_LEFT, GL_NEGATIVE_ONE_TO_ONE);
    glDisable(GL_POLYGON_OFFSET_FILL);
    glPolygonOffset(0.0f, 0.0f);
    glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
    glCullFace(GL_BACK);
    glPixelStorei(GL_PACK_ALIGNMENT, 4);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
    // A leftover row length silently widens every later readback, so the next
    // test writes past the buffer it sized for itself.
    glPixelStorei(GL_PACK_ROW_LENGTH, 0);
    glPixelStorei(GL_PACK_SKIP_PIXELS, 0);
    glPixelStorei(GL_PACK_SKIP_ROWS, 0);
    glPixelStorei(GL_PACK_SWAP_BYTES, GL_FALSE);
    glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
    glPixelStorei(GL_UNPACK_IMAGE_HEIGHT, 0);
    glPixelStorei(GL_UNPACK_SKIP_PIXELS, 0);
    glPixelStorei(GL_UNPACK_SKIP_ROWS, 0);
    glPixelStorei(GL_UNPACK_SKIP_IMAGES, 0);
    glPixelStorei(GL_UNPACK_SWAP_BYTES, GL_FALSE);
    // debug output is off in a non-debug context; a test that turns it on
    // must not leave it on for the next one
    glDisable(GL_DEBUG_OUTPUT);

    // constant attribute values are context state and persist across tests
    {
        GLint n = 0;

        glGetIntegerv(GL_MAX_VERTEX_ATTRIBS, &n);

        if (n <= 0 || n > 64) n = 16;

        for (GLint i = 0; i < n; i++)
            glVertexAttrib4f((GLuint)i, 0.0f, 0.0f, 0.0f, 1.0f);
    }

    glViewport(0, 0, 1, 1);
    glScissor(0, 0, 0, 0);
    glDepthRange(0.0, 1.0);

    mgl_drain_errors();
}

GLenum mgl_drain_errors(void)
{
    GLenum first = GL_NO_ERROR, e;
    int guard = 0;

    while ((e = glGetError()) != GL_NO_ERROR && guard++ < 64)
        if (first == GL_NO_ERROR) first = e;

    return first;
}

int mgl_target_create(MGLTestTarget *t, GLsizei w, GLsizei h,
                      GLenum color_internalformat, int want_depth_stencil)
{
    GLenum status;

    memset(t, 0, sizeof *t);
    t->width = w;
    t->height = h;

    glGenTextures(1, &t->color);
    glBindTexture(GL_TEXTURE_2D, t->color);
    glTexStorage2D(GL_TEXTURE_2D, 1, color_internalformat, w, h);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);

    glGenFramebuffers(1, &t->fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, t->fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, t->color, 0);

    if (want_depth_stencil)
    {
        glGenTextures(1, &t->depth_stencil);
        glBindTexture(GL_TEXTURE_2D, t->depth_stencil);
        glTexStorage2D(GL_TEXTURE_2D, 1, GL_DEPTH24_STENCIL8, w, h);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT,
                               GL_TEXTURE_2D, t->depth_stencil, 0);
    }

    status = glCheckFramebufferStatus(GL_FRAMEBUFFER);

    if (status != GL_FRAMEBUFFER_COMPLETE)
    {
        fprintf(stderr, "harness: fbo incomplete 0x%x\n", status);
        mgl_target_destroy(t);
        return 0;
    }

    glViewport(0, 0, w, h);

    return 1;
}

void mgl_target_destroy(MGLTestTarget *t)
{
    if (t->fbo)           glDeleteFramebuffers(1, &t->fbo);
    if (t->color)         glDeleteTextures(1, &t->color);
    if (t->depth_stencil) glDeleteTextures(1, &t->depth_stencil);

    memset(t, 0, sizeof *t);
}

void mgl_target_bind(const MGLTestTarget *t)
{
    glBindFramebuffer(GL_FRAMEBUFFER, t->fbo);
    glViewport(0, 0, t->width, t->height);
}

unsigned char *mgl_read_rgba8(const MGLTestTarget *t)
{
    size_t n = (size_t)t->width * (size_t)t->height * 4;
    unsigned char *px = (unsigned char *)malloc(n);

    if (!px) return NULL;

    memset(px, 0, n);

    glBindFramebuffer(GL_READ_FRAMEBUFFER, t->fbo);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glPixelStorei(GL_PACK_ROW_LENGTH, 0);
    glReadPixels(0, 0, t->width, t->height, GL_RGBA, GL_UNSIGNED_BYTE, px);

    return px;
}

void mgl_pixel_at(const unsigned char *px, const MGLTestTarget *t,
                  int x, int y, unsigned char out[4])
{
    const unsigned char *p = px + ((size_t)y * (size_t)t->width + (size_t)x) * 4;

    out[0] = p[0]; out[1] = p[1]; out[2] = p[2]; out[3] = p[3];
}

static GLuint compile_stage(GLenum stage, const char *src, char *log, int log_size)
{
    GLuint s = glCreateShader(stage);
    GLint ok = 0;

    glShaderSource(s, 1, &src, NULL);
    glCompileShader(s);
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);

    if (!ok)
    {
        if (log && log_size > 0) glGetShaderInfoLog(s, log_size, NULL, log);
        glDeleteShader(s);
        return 0;
    }

    return s;
}

static GLuint link_program(GLuint *stages, int n, char *log, int log_size)
{
    GLuint p = glCreateProgram();
    GLint ok = 0;

    for (int i = 0; i < n; i++) glAttachShader(p, stages[i]);

    glLinkProgram(p);
    glGetProgramiv(p, GL_LINK_STATUS, &ok);

    for (int i = 0; i < n; i++) { glDetachShader(p, stages[i]); glDeleteShader(stages[i]); }

    if (!ok)
    {
        if (log && log_size > 0) glGetProgramInfoLog(p, log_size, NULL, log);
        glDeleteProgram(p);
        return 0;
    }

    return p;
}

GLuint mgl_build_program(const char *vs_src, const char *fs_src, char *log, int log_size)
{
    GLuint st[2];

    if (log && log_size) log[0] = 0;

    st[0] = compile_stage(GL_VERTEX_SHADER, vs_src, log, log_size);
    if (!st[0]) return 0;

    st[1] = compile_stage(GL_FRAGMENT_SHADER, fs_src, log, log_size);
    if (!st[1]) { glDeleteShader(st[0]); return 0; }

    return link_program(st, 2, log, log_size);
}

GLuint mgl_build_compute_program(const char *cs_src, char *log, int log_size)
{
    GLuint st[1];

    if (log && log_size) log[0] = 0;

    st[0] = compile_stage(GL_COMPUTE_SHADER, cs_src, log, log_size);
    if (!st[0]) return 0;

    return link_program(st, 1, log, log_size);
}

GLuint mgl_fullscreen_quad(GLuint *out_vbo)
{
    static const float verts[] = {
        -1.0f, -1.0f,   1.0f, -1.0f,   1.0f,  1.0f,
        -1.0f, -1.0f,   1.0f,  1.0f,  -1.0f,  1.0f,
    };
    GLuint vao = 0, vbo = 0;

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);

    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof verts, verts, GL_STATIC_DRAW);

    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 2 * sizeof(float), NULL);

    if (out_vbo) *out_vbo = vbo;

    return vao;
}

// ---------------------------------------------------------------------------
// Work left open on the command buffer

const char *const mgl_open_work_names[MGL_OPEN_WORK_KINDS] = {
    "a compute dispatch", "a draw", "a scissored, masked clear", "a fence"
};

void mgl_leave_open(MGLOpenWork how)
{
    static const char *vs =
        "#version 330 core\n"
        "layout(location = 0) in vec2 p;\n"
        "void main() { gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *fs =
        "#version 330 core\n"
        "out vec4 c;\n"
        "void main() { c = vec4(0.0, 1.0, 0.0, 1.0); }\n";
    static const char *cs =
        "#version 430 core\n"
        "layout(local_size_x = 4) in;\n"
        "layout(std430, binding = 7) buffer B { uint v[]; };\n"
        "void main() { v[gl_GlobalInvocationID.x] = gl_GlobalInvocationID.x + 1u; }\n";
    static GLuint draw_prog, compute_prog, vao, ssbo;
    GLint prog = 0, old_vao = 0;

    if (!draw_prog)
    {
        draw_prog = mgl_build_program(vs, fs, NULL, 0);
        compute_prog = mgl_build_compute_program(cs, NULL, 0);
        vao = mgl_fullscreen_quad(NULL);
        glGenBuffers(1, &ssbo);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, ssbo);
        {
            static const GLuint zero[16];

            glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof zero, zero, GL_DYNAMIC_DRAW);
        }
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
        glBindVertexArray(0);
    }

    glGetIntegerv(GL_CURRENT_PROGRAM, &prog);
    glGetIntegerv(GL_VERTEX_ARRAY_BINDING, &old_vao);

    // waits for the pass that loads it; a dispatch leaves it waiting
    glClearColor(1.0f, 0.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    glClearColor(0.0f, 0.0f, 0.0f, 0.0f);

    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 7, ssbo);

    if (how == MGL_OPEN_COMPUTE)
    {
        glUseProgram(compute_prog);
        glDispatchCompute(4, 1, 1);
    }
    else
    {
        glUseProgram(draw_prog);
        glBindVertexArray(vao);
        glDrawArrays(GL_TRIANGLES, 0, 6);

        if (how == MGL_OPEN_CLEAR)
        {
            glEnable(GL_SCISSOR_TEST);
            glScissor(0, 0, 2, 2);
            glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_FALSE);
            glClearColor(0.0f, 0.0f, 1.0f, 1.0f);
            glClear(GL_COLOR_BUFFER_BIT);
            glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
            glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
            glDisable(GL_SCISSOR_TEST);
        }
        else if (how == MGL_OPEN_FENCE)
            glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
    }

    glUseProgram((GLuint)prog);
    glBindVertexArray((GLuint)old_vao);
}

void mgl_open_work_pixel(MGLOpenWork how, int x, int y, unsigned char rgba[4])
{
    rgba[0] = how == MGL_OPEN_COMPUTE ? 255 : 0;
    rgba[1] = how == MGL_OPEN_COMPUTE || (how == MGL_OPEN_CLEAR && x < 2 && y < 2) ? 0 : 255;
    rgba[2] = how == MGL_OPEN_CLEAR && x < 2 && y < 2 ? 255 : 0;
    rgba[3] = 255;
}

const char *mgl_open_work_check(MGLOpenWork how, const unsigned char *px, int w, int h)
{
    static char why[160];

    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++)
        {
            const unsigned char *p = px + ((size_t)y * w + x) * 4;
            unsigned char want[4];

            mgl_open_work_pixel(how, x, y, want);

            for (int c = 0; c < 4; c++)
                if (p[c] < want[c] - 2 || p[c] > want[c] + 2)
                {
                    snprintf(why, sizeof why, "after %s, pixel %d,%d is %d,%d,%d,%d, want %d,%d,%d,%d",
                             mgl_open_work_names[how], x, y, p[0], p[1], p[2], p[3],
                             want[0], want[1], want[2], want[3]);
                    return why;
                }
        }

    return NULL;
}

// Draws a full-screen quad with prog into three columns of a 12x4 target:
// glDrawArrays, glDrawElements and glMultiDrawElementsIndirect, one column
// each. Every column must come out as want (RGBA8) and no GL error may be
// raised. Returns how many columns failed (3 when no target could be made);
// why says which, and what each held.
int mgl_draw_three_ways(GLuint prog, const unsigned char want[4], char *why, int why_size)
{
    static const GLuint idx[6] = { 0, 1, 2, 3, 4, 5 };
    static const char *names[3] = { "glDrawArrays", "glDrawElements", "glMultiDrawElementsIndirect" };
    const GLuint cmd[5] = { 6, 1, 0, 0, 0 };
    MGLTestTarget t;
    GLuint vao, vbo, ebo, ibo;
    int failed = 0;
    GLenum err;

    if (why && why_size) why[0] = 0;
    if (!mgl_target_create(&t, 12, 4, GL_RGBA8, 0))
    {
        if (why) snprintf(why, (size_t)why_size, "no target");
        return 3;
    }

    mgl_target_bind(&t);
    glClearColor(0, 0, 0, 0);
    glClear(GL_COLOR_BUFFER_BIT);
    vao = mgl_fullscreen_quad(&vbo);
    glGenBuffers(1, &ebo);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof idx, idx, GL_STATIC_DRAW);
    glGenBuffers(1, &ibo);
    glBindBuffer(GL_DRAW_INDIRECT_BUFFER, ibo);
    glBufferData(GL_DRAW_INDIRECT_BUFFER, sizeof cmd, cmd, GL_STATIC_DRAW);
    glUseProgram(prog);

    for (int k = 0; k < 3; k++)
    {
        glViewport(k * 4, 0, 4, 4);
        if (k == 0)      glDrawArrays(GL_TRIANGLES, 0, 6);
        else if (k == 1) glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_INT, 0);
        else             glMultiDrawElementsIndirect(GL_TRIANGLES, GL_UNSIGNED_INT, 0, 1, 0);
    }

    err = mgl_drain_errors();

    unsigned char *px = mgl_read_rgba8(&t);

    for (int k = 0; k < 3 && px; k++)
    {
        unsigned char c[4];

        mgl_pixel_at(px, &t, k * 4 + 2, 2, c);
        if (abs(c[0] - want[0]) > 2 || abs(c[1] - want[1]) > 2 || abs(c[2] - want[2]) > 2 || abs(c[3] - want[3]) > 2)
        {
            size_t used = why ? strlen(why) : 0;

            failed++;
            if (why && (int)used < why_size)
                snprintf(why + used, (size_t)why_size - used, "%s wrote %u,%u,%u,%u; ",
                         names[k], c[0], c[1], c[2], c[3]);
        }
    }
    if (!px)
        failed = 3;
    free(px);

    if (err != GL_NO_ERROR)
    {
        size_t used = why ? strlen(why) : 0;

        failed += failed ? 0 : 1;
        if (why && (int)used < why_size)
            snprintf(why + used, (size_t)why_size - used, "GL error 0x%x", err);
    }

    glUseProgram(0);
    glBindBuffer(GL_DRAW_INDIRECT_BUFFER, 0);
    glDeleteBuffers(1, &ibo);
    glDeleteBuffers(1, &ebo);
    glDeleteBuffers(1, &vbo);
    glDeleteVertexArrays(1, &vao);
    mgl_target_destroy(&t);

    return failed;
}

// Commits n command buffers, each carrying one compute dispatch and no draw,
// that the driver is told completed with the Metal error code
// (MGL_TEST_FAIL_COMPLETIONS, MGL_TEST_FAIL_COMPLETION_CODE), and waits for
// them. glFinish returns only once their completion handlers have run, so no
// sleep is needed after it.
int mgl_fail_command_buffers(int n, unsigned code)
{
    static const char *cs =
        "#version 450\n"
        "layout(local_size_x = 1) in;\n"
        "layout(std430, binding = 0) buffer B { uint v; };\n"
        "void main() { v = 1u; }\n";
    char log[1024];
    GLuint prog = mgl_build_compute_program(cs, log, sizeof log), ssbo, before = 0, after = 0;

    if (!prog)
        return -1;

    glGenBuffers(1, &ssbo);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, ssbo);
    glBufferData(GL_SHADER_STORAGE_BUFFER, 16, NULL, GL_DYNAMIC_DRAW);
    glUseProgram(prog);
    glFinish();

    MGLget(NULL, MGL_STAT_COMMITS, &before);
    MGLset(NULL, MGL_TEST_FAIL_COMPLETION_CODE, code);
    MGLset(NULL, MGL_TEST_FAIL_COMPLETIONS, (GLuint)n);
    for (int i = 0; i < n; i++)
    {
        glDispatchCompute(1, 1, 1);
        glFlush();
    }
    glFinish();
    MGLset(NULL, MGL_TEST_FAIL_COMPLETIONS, 0);
    MGLset(NULL, MGL_TEST_FAIL_COMPLETION_CODE, 0);
    MGLget(NULL, MGL_STAT_COMMITS, &after);

    glUseProgram(0);
    glDeleteBuffers(1, &ssbo);
    glDeleteProgram(prog);

    return (int)(after - before);
}

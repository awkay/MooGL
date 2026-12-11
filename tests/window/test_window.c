/*
 * test_window.c
 * Copyright (C) The MooGL Project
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
 * What only shows with a real window, through MooGL's GLFW: the context
 * version a request gets, the default viewport, the window framebuffer's
 * size and stencil, and state kept from one frame to the next.
 */

#include <GL/glcorearb.h>
#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>
#define GLFW_EXPOSE_NATIVE_COCOA
#include <GLFW/glfw3native.h>
#include <objc/message.h>
#include <objc/runtime.h>

#include "MGLContext.h"

#include <dlfcn.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// the compatibility profile calls this test makes; libmoogl exports them
#define GL_QUADS 0x0007
void glBegin(GLenum mode);
void glEnd(void);
void glVertex2f(GLfloat x, GLfloat y);
void glColor3f(GLfloat r, GLfloat g, GLfloat b);

static int fails;

static void check(int ok, const char *what)
{
    printf("  [%s] %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) fails++;
}

static const char *vs =
    "#version 330 core\n"
    "void main() {\n"
    "    vec2 p = vec2((gl_VertexID & 1) * 4.0 - 1.0, (gl_VertexID & 2) * 2.0 - 1.0);\n"
    "    gl_Position = vec4(p, 0.0, 1.0);\n"
    "}\n";

static const char *fs =
    "#version 330 core\n"
    "out vec4 color;\n"
    "void main() { color = vec4(0.0, 1.0, 0.0, 1.0); }\n";

static const char *es_vs =
    "#version 300 es\n"
    "void main() {\n"
    "    vec2 p = vec2(float(gl_VertexID & 1) * 4.0 - 1.0, float(gl_VertexID & 2) * 2.0 - 1.0);\n"
    "    gl_Position = vec4(p, 0.0, 1.0);\n"
    "}\n";

static const char *es_fs =
    "#version 300 es\n"
    "precision mediump float;\n"
    "out vec4 color;\n"
    "void main() { color = vec4(0.0, 1.0, 0.0, 1.0); }\n";

static GLuint programOf(const char *v, const char *f)
{
    GLuint p = glCreateProgram();
    const char *src[2] = { v, f };
    GLenum stage[2] = { GL_VERTEX_SHADER, GL_FRAGMENT_SHADER };

    for (int i = 0; i < 2; i++) {
        GLuint s = glCreateShader(stage[i]);
        glShaderSource(s, 1, &src[i], NULL);
        glCompileShader(s);
        glAttachShader(p, s);
    }
    glLinkProgram(p);
    return p;
}

static GLuint program(void)
{
    return programOf(vs, fs);
}

static void pixel(int x, int y, unsigned char out[4])
{
    glReadPixels(x, y, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, out);
}

static int green(const unsigned char p[4]) { return p[0] < 30 && p[1] > 220 && p[2] < 30; }
static int red(const unsigned char p[4])   { return p[0] > 220 && p[1] < 30 && p[2] < 30; }

// one solid colour, set with glUniform4f(0, ...)
static const char *solid_fs =
    "#version 330 core\n"
    "#extension GL_ARB_explicit_uniform_location : require\n"
    "layout(location = 0) uniform vec4 c;\n"
    "out vec4 o;\n"
    "void main() { o = c; }\n";

static int same(const unsigned char a[4], const unsigned char b[4])
{
    for (int i = 0; i < 3; i++)
        if (a[i] > b[i] + 2 || b[i] > a[i] + 2)
            return 0;
    return 1;
}

// a pixel of the front buffer; the read buffer goes back to its initial GL_BACK
static void frontPixel(int x, int y, unsigned char out[4])
{
    glReadBuffer(GL_FRONT);
    pixel(x, y, out);
    glReadBuffer(GL_BACK);
}

static void setColour(const unsigned char c[4])
{
    glUniform4f(0, c[0] / 255.0f, c[1] / 255.0f, c[2] / 255.0f, 1);
}

static GLuint restores(void)
{
    GLuint n = 0;

    MGLget(NULL, MGL_STAT_BACK_BUFFER_RESTORES, &n);
    return n;
}

static GLuint stat(int which)
{
    GLuint n = 0;

    MGLget(NULL, which, &n);
    return n;
}

static GLuint drawBuffersMade(void)
{
    GLuint n = 0;

    MGLget(NULL, MGL_STAT_DRAW_BUFFERS_MADE, &n);
    return n;
}

static GLuint presented(void)
{
    GLuint n = 0;

    MGLget(NULL, MGL_STAT_FRAMES_PRESENTED, &n);
    return n;
}

// Whether the layer MooGL shows a window's frames with is opaque
static int layerOpaque(GLFWwindow *win)
{
    id view = glfwGetCocoaView(win);
    id layer = view ? ((id (*)(id, SEL))objc_msgSend)(view, sel_registerName("layer")) : NULL;

    if (layer == NULL)
        return -1;
    return ((signed char (*)(id, SEL))objc_msgSend)(layer, sel_registerName("isOpaque")) ? 1 : 0;
}

// A GL window is opaque unless the application asked for a transparent
// framebuffer: alpha in it does not let the desktop through, and in full
// screen the layer can go to the display directly, not through the compositor
static void layerOpacity(void)
{
    glfwDefaultWindowHints();
    glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
    GLFWwindow *plain = glfwCreateWindow(64, 64, "opaque", NULL, NULL);
    glfwWindowHint(GLFW_TRANSPARENT_FRAMEBUFFER, GLFW_TRUE);
    GLFWwindow *clear = glfwCreateWindow(64, 64, "transparent", NULL, NULL);

    check(plain && clear, "a window and a transparent-framebuffer window");
    if (plain)
        check(layerOpaque(plain) == 1, "a window's layer is opaque");
    if (clear)
        check(layerOpaque(clear) == 0 && glfwGetWindowAttrib(clear, GLFW_TRANSPARENT_FRAMEBUFFER),
              "a GLFW_TRANSPARENT_FRAMEBUFFER window's layer is not opaque");
    if (plain)
        glfwDestroyWindow(plain);
    if (clear)
        glfwDestroyWindow(clear);
    glfwDefaultWindowHints();
}

// MGL keeps the back buffer across a swap unless MGL_SWAP_UNDEFINED is set
// (run with it in the environment, the checks that rely on what BACK held
// before a swap check only what GL promises)
static int backKept(void)
{
    GLuint undefined = 0;

    MGLget(NULL, MGL_SWAP_UNDEFINED, &undefined);
    return !undefined;
}

// Frames the way a double-buffered game draws them: no glDrawBuffer, so into
// the back buffer, then a swap. GL_FRONT is the frame last shown at any time,
// also while the next one is being drawn. GL leaves the back buffer undefined
// after a swap; MGL keeps it, copying the frame shown back in only when a
// frame does not start by clearing all of it.
static void backBufferFrames(void)
{
    static const unsigned char colours[][4] = {
        { 255, 0, 0 }, { 0, 255, 0 }, { 0, 0, 255 }, { 255, 255, 0 },
        { 0, 255, 255 }, { 255, 0, 255 }, { 255, 255, 255 }, { 0, 0, 0 },
    };
    static const unsigned char grey[4] = { 128, 128, 128 };
    const int frames = (int)(sizeof colours / sizeof colours[0]);
    GLint drawbuf = 0, readbuf = 0, doublebuf = 0;
    GLuint vao, prog, before, copies;
    int w, h, ok;

    glfwDefaultWindowHints();
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GLFW_TRUE);
    GLFWwindow *win = glfwCreateWindow(320, 240, "MooGL back buffer frames", NULL, NULL);
    check(win != NULL, "a second double-buffered window");
    if (!win)
        return;

    glfwMakeContextCurrent(win);
    glGetIntegerv(GL_DRAW_BUFFER, &drawbuf);
    glGetIntegerv(GL_READ_BUFFER, &readbuf);
    glGetFramebufferParameteriv(GL_DRAW_FRAMEBUFFER, GL_DOUBLEBUFFER, &doublebuf);
    check(drawbuf == GL_BACK && readbuf == GL_BACK && doublebuf,
          "a double-buffered window starts drawing and reading GL_BACK");

    prog = programOf(vs, solid_fs);
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glUseProgram(prog);

    for (int interval = 1; interval >= 0; interval--)
    {
        unsigned char got[4], undrawn[4], fl[4], fr[4], shownL[4], shownR[4];
        int kept = backKept();

        glfwSwapInterval(interval);
        glfwGetFramebufferSize(win, &w, &h);
        glViewport(0, 0, w, h);
        glDisable(GL_SCISSOR_TEST);
        setColour(grey);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        glfwSwapBuffers(win);
        frontPixel(w / 4, h / 2, shownL);
        frontPixel(3 * w / 4, h / 2, shownR);

        // each frame draws one half, the left or the right, without clearing:
        // the other half is still the last frame's, GL_FRONT is the last frame
        // until the swap and this one after it
        ok = 1;
        before = presented();
        copies = restores();
        for (int i = 0; i < frames; i++)
        {
            const unsigned char *c = colours[i];
            const unsigned char *kept = i ? colours[i - 1] : grey;
            int half = i & 1, x = half ? 3 * w / 4 : w / 4, other = half ? w / 4 : 3 * w / 4;

            glEnable(GL_SCISSOR_TEST);
            glScissor(half ? w / 2 : 0, 0, w / 2, h);
            setColour(c);
            glDrawArrays(GL_TRIANGLES, 0, 3);
            glDisable(GL_SCISSOR_TEST);

            pixel(x, h / 2, got);
            pixel(other, h / 2, undrawn);
            frontPixel(w / 4, h / 2, fl);
            frontPixel(3 * w / 4, h / 2, fr);
            if (!same(got, c) || (backKept() && !same(undrawn, i ? kept : (half ? shownL : shownR))) ||
                !same(fl, shownL) || !same(fr, shownR))
            {
                printf("  interval %d frame %d: back %u,%u,%u and %u,%u,%u, front %u,%u,%u and %u,%u,%u\n",
                       interval, i, got[0], got[1], got[2], undrawn[0], undrawn[1], undrawn[2],
                       fl[0], fl[1], fl[2], fr[0], fr[1], fr[2]);
                ok = 0;
            }

            glfwSwapBuffers(win);

            frontPixel(w / 4, h / 2, shownL);
            frontPixel(3 * w / 4, h / 2, shownR);
            if (!same(half ? shownR : shownL, c) || (backKept() && !same(half ? shownL : shownR, undrawn)))
            {
                printf("  interval %d frame %d: shown %u,%u,%u and %u,%u,%u\n", interval, i,
                       shownL[0], shownL[1], shownL[2], shownR[0], shownR[1], shownR[2]);
                ok = 0;
            }
        }
        check(ok && presented() - before == (GLuint)frames && restores() - copies == (kept ? (GLuint)frames : 0),
              !kept ? (interval ? "with vsync on and MGL_SWAP_UNDEFINED, half a frame drawn is shown, with no copy"
                                : "with vsync off and MGL_SWAP_UNDEFINED, half a frame drawn is shown, with no copy")
              : interval ? "with vsync on, half a frame drawn keeps the other half, and GL_FRONT is the frame shown"
                         : "with vsync off, half a frame drawn keeps the other half, and GL_FRONT is the frame shown");

        // frames that start with a clear of the whole window cost no copy
        before = presented();
        copies = restores();
        ok = 1;
        for (int i = 0; i < 4; i++)
        {
            const unsigned char *c = colours[i];

            glClearColor(0, 0, 0, 1);
            glClear(GL_COLOR_BUFFER_BIT);
            setColour(c);
            glDrawArrays(GL_TRIANGLES, 0, 3);
            pixel(w / 2, h / 2, got);
            glfwSwapBuffers(win);
            frontPixel(w / 2, h / 2, fl);
            ok &= same(got, c) && same(fl, c);
        }
        check(ok && presented() - before == 4 && restores() == copies,
              interval ? "with vsync on, frames that clear first are shown with no copy into the back buffer"
                       : "with vsync off, frames that clear first are shown with no copy into the back buffer");

        // a swap with no draws shows the same frame again, and GL_FRONT stays it
        {
            const unsigned char *c = colours[3];

            frontPixel(w / 2, h / 2, shownL);
            before = presented();
            copies = restores();
            glfwSwapBuffers(win);
            glfwSwapBuffers(win);
            frontPixel(w / 2, h / 2, fl);
            ok = presented() - before == 2 && restores() == copies && same(fl, shownL);

            // and the next frame, drawn over half of it, keeps the rest
            glEnable(GL_SCISSOR_TEST);
            glScissor(0, 0, w / 2, h);
            setColour(c);
            glDrawArrays(GL_TRIANGLES, 0, 3);
            glDisable(GL_SCISSOR_TEST);
            pixel(w / 4, h / 2, got);
            pixel(3 * w / 4, h / 2, undrawn);
            glfwSwapBuffers(win);
            frontPixel(w / 4, h / 2, fl);
            frontPixel(3 * w / 4, h / 2, fr);
            check(ok && same(got, c) && same(fl, c) && (!kept || (same(undrawn, shownL) && same(fr, shownL))) &&
                  glGetError() == GL_NO_ERROR,
                  interval ? "with vsync on, a swap with no draws shows the frame again and keeps GL_FRONT"
                           : "with vsync off, a swap with no draws shows the frame again and keeps GL_FRONT");
        }

        // a resize between frames: the next frame covers the new size
        {
            const unsigned char *c = colours[5];
            int nw, nh, ow = w, oh = h;
            double until = glfwGetTime() + 2.0;

            glfwSetWindowSize(win, interval ? 400 : 320, interval ? 300 : 240);
            do {
                glfwPollEvents();
                glfwGetFramebufferSize(win, &nw, &nh);
            } while (nw == ow && nh == oh && glfwGetTime() < until);

            glViewport(0, 0, nw, nh);
            setColour(c);
            glDrawArrays(GL_TRIANGLES, 0, 3);
            pixel(nw - 1, nh - 1, got);
            pixel(0, 0, undrawn);
            glfwSwapBuffers(win);
            frontPixel(nw - 1, nh - 1, fl);
            frontPixel(0, 0, fr);
            check(nw != ow && same(got, c) && same(undrawn, c) && same(fl, c) && same(fr, c) &&
                  glGetError() == GL_NO_ERROR,
                  interval ? "with vsync on, a frame after a resize covers the new size and is shown"
                           : "with vsync off, a frame after a resize covers the new size and is shown");
            w = nw;
            h = nh;
        }

        // a resize after a swap, then a draw into FRONT: it covers the new
        // size, in a FRONT of that size (the one the swap showed may still be
        // at the present queue, at the old size, and must not be written)
        {
            const unsigned char *c = colours[3];
            int nw, nh, ow = w, oh = h;
            double until = glfwGetTime() + 2.0;

            glfwSwapBuffers(win);
            glfwSetWindowSize(win, interval ? 360 : 300, interval ? 270 : 220);
            do {
                glfwPollEvents();
                glfwGetFramebufferSize(win, &nw, &nh);
            } while (nw == ow && nh == oh && glfwGetTime() < until);

            glViewport(0, 0, nw, nh);
            glDrawBuffer(GL_FRONT);
            setColour(c);
            glDrawArrays(GL_TRIANGLES, 0, 3);
            glDrawBuffer(GL_BACK);
            frontPixel(nw - 1, nh - 1, fl);
            frontPixel(0, 0, fr);
            check(nw != ow && same(fl, c) && same(fr, c) && glGetError() == GL_NO_ERROR,
                  interval ? "with vsync on, a draw into FRONT after a resize covers the new size"
                           : "with vsync off, a draw into FRONT after a resize covers the new size");
            w = nw;
            h = nh;
            glViewport(0, 0, w, h);
            glClear(GL_COLOR_BUFFER_BIT);
            glfwSwapBuffers(win);
        }

        // drawing into the front buffer: it is there to read at once, the
        // back buffer keeps its frame, and the swap shows BACK's frame, which
        // becomes FRONT (17.4.1)
        {
            const unsigned char *c = colours[1];

            GLuint flushed;

            pixel(w / 2, h / 2, undrawn);
            flushed = presented();
            glFlush();
            check(presented() == flushed, interval ? "with vsync on, a flush after drawing only BACK shows nothing"
                                                   : "with vsync off, a flush after drawing only BACK shows nothing");
            flushed = presented();
            glDrawBuffer(GL_FRONT);
            setColour(c);
            glDrawArrays(GL_TRIANGLES, 0, 3);
            glFlush();
            check(presented() - flushed == 1 && glGetError() == GL_NO_ERROR,
                  interval ? "with vsync on, glFlush after a draw into GL_FRONT shows it"
                           : "with vsync off, glFlush after a draw into GL_FRONT shows it");
            flushed = presented();
            glFlush();
            glFinish();
            check(presented() == flushed, interval ? "with vsync on, a second flush shows nothing more"
                                                   : "with vsync off, a second flush shows nothing more");
            frontPixel(w / 2, h / 2, fl);
            pixel(w / 2, h / 2, got);
            before = presented();
            glfwSwapBuffers(win);
            frontPixel(w / 2, h / 2, fr);
            glDrawBuffer(GL_BACK);
            check(same(fl, c) && same(got, undrawn) && presented() - before == 1 && same(fr, undrawn) &&
                  glGetError() == GL_NO_ERROR,
                  interval ? "with vsync on, a draw into GL_FRONT shows at once to reads, and the swap shows BACK"
                           : "with vsync off, a draw into GL_FRONT shows at once to reads, and the swap shows BACK");
        }

        // drawing into both buffers, GL_FRONT_AND_BACK: each has the draw,
        // blended against its own contents, and the swap shows it
        {
            const unsigned char *c = colours[2];
            unsigned char fb[4], bb[4];

            glClearColor(1, 0, 0, 1);
            glClear(GL_COLOR_BUFFER_BIT);
            glfwSwapBuffers(win);
            glClearColor(0, 1, 0, 1);
            glClear(GL_COLOR_BUFFER_BIT);
            glDrawBuffer(GL_FRONT_AND_BACK);
            glEnable(GL_BLEND);
            glBlendFunc(GL_ONE, GL_ONE);
            setColour(c);
            glDrawArrays(GL_TRIANGLES, 0, 3);
            glDisable(GL_BLEND);
            glDrawBuffer(GL_BACK);
            frontPixel(w / 2, h / 2, fb);
            pixel(w / 2, h / 2, bb);
            glfwSwapBuffers(win);
            frontPixel(w / 2, h / 2, fr);
            check(fb[0] > 250 && fb[1] < 5 && fb[2] > 250 && bb[0] < 5 && bb[1] > 250 && bb[2] > 250 &&
                  same(fr, bb) && glGetError() == GL_NO_ERROR,
                  interval ? "with vsync on, a draw under GL_FRONT_AND_BACK blends into each buffer"
                           : "with vsync off, a draw under GL_FRONT_AND_BACK blends into each buffer");
        }

        // the window's one depth buffer is kept across the swap, whichever
        // texture BACK draws into after it. A guard only: when each colour
        // buffer had its own depth, BACK's was kept across a swap too. The
        // check after it, and the GPU test
        // framebuffer.the_window_has_one_depth_and_stencil_buffer_for_both_colour_buffers,
        // fail without the one shared depth buffer.
        {
            static const unsigned char black[4] = { 0, 0, 0 }, yellow[4] = { 255, 255, 0 };
            unsigned char after[4];

            glDisable(GL_SCISSOR_TEST);
            glDisable(GL_BLEND);
            glClearColor(0, 0, 0, 1);
            glClearDepth(0.0);
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
            glClearDepth(1.0);
            glfwSwapBuffers(win);
            setColour(black);
            glDrawArrays(GL_TRIANGLES, 0, 3);
            glEnable(GL_DEPTH_TEST);
            glDepthFunc(GL_LESS);
            setColour(yellow);
            glDrawArrays(GL_TRIANGLES, 0, 3);
            glDisable(GL_DEPTH_TEST);
            pixel(w / 2, h / 2, after);
            check(after[0] < 5 && after[1] < 5 && glGetError() == GL_NO_ERROR,
                  interval ? "with vsync on, the depth buffer is kept across a swap"
                           : "with vsync off, the depth buffer is kept across a swap");
        }

        // FRONT and BACK test against one depth buffer across a swap: depth
        // cleared to 0 under FRONT, then to 1 under BACK, then a swap; a draw
        // into FRONT at depth 0.5 passes LESS. With a depth buffer per colour
        // buffer, FRONT's still held 0 and the draw failed.
        {
            static const unsigned char yellow[4] = { 255, 255, 0 };
            unsigned char after[4];

            glDisable(GL_SCISSOR_TEST);
            glDrawBuffer(GL_FRONT);
            glClearDepth(0.0);
            glClear(GL_DEPTH_BUFFER_BIT);
            glDrawBuffer(GL_BACK);
            glClearColor(0, 0, 0, 1);
            glClearDepth(1.0);
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
            glfwSwapBuffers(win);
            glDrawBuffer(GL_FRONT);
            glEnable(GL_DEPTH_TEST);
            glDepthFunc(GL_LESS);
            setColour(yellow);
            glDrawArrays(GL_TRIANGLES, 0, 3);
            glDisable(GL_DEPTH_TEST);
            glDrawBuffer(GL_BACK);
            frontPixel(w / 2, h / 2, after);
            check(same(after, yellow) && glGetError() == GL_NO_ERROR,
                  interval ? "with vsync on, FRONT and BACK share one depth buffer across a swap"
                           : "with vsync off, FRONT and BACK share one depth buffer across a swap");
        }

        // a glFlush, glFinish or glClientWaitSync with GL_SYNC_FLUSH_COMMANDS_BIT
        // right after the swap, as fence-paced games do (frames that only
        // clear, and frames that also draw): with nothing to draw
        // it opens no pass and BACK keeps its debt, which the next frame's
        // clear drops -- each frame costs what one without it does
        {
            static const unsigned char white[4] = { 255, 255, 255 };
            GLuint passes[4], restored[4], sent[4];

            glDisable(GL_SCISSOR_TEST);
            glDrawBuffer(GL_BACK);
            setColour(white);
            for (int mode = 0; mode < 4; mode++)
            {
                GLuint p0 = 0, r0 = 0, c0 = 0;

                for (int i = 0; i < 25; i++)
                {
                    if (i == 5)
                    {
                        p0 = stat(MGL_STAT_RENDER_PASSES);
                        r0 = stat(MGL_STAT_BACK_BUFFER_RESTORES);
                        c0 = stat(MGL_STAT_COMMITS);
                    }
                    glDrawBuffer(GL_BACK);
                    glClearColor(0, 0, (GLfloat)(i & 1), 1);
                    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
                    if (i & 2)
                    {
                        glBindVertexArray(vao);
                        glDrawArrays(GL_TRIANGLES, 0, 3);
                    }
                    // an application that unbinds its vertex array after drawing
                    glBindVertexArray(0);
                    glfwSwapBuffers(win);
                    glfwPollEvents();
                    if (mode == 1)
                        glFlush();
                    else if (mode == 2)
                        glFinish();
                    else if (mode == 3)
                    {
                        GLsync f = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
                        glClientWaitSync(f, GL_SYNC_FLUSH_COMMANDS_BIT, 0);
                        glDeleteSync(f);
                    }
                }
                glBindVertexArray(vao);
                passes[mode] = stat(MGL_STAT_RENDER_PASSES) - p0;
                restored[mode] = stat(MGL_STAT_BACK_BUFFER_RESTORES) - r0;
                sent[mode] = stat(MGL_STAT_COMMITS) - c0;
            }
            for (int mode = 1; mode < 4; mode++)
            {
                static const char *what[] = { "", "glFlush", "glFinish", "glClientWaitSync" };
                char msg[160];

                snprintf(msg, sizeof msg, "with vsync %s, a %s after each swap adds no pass, restore or commit (but the fence's) "
                         "(%u passes, %u commits, %u restores in 20 frames; %u passes, %u commits without it)",
                         interval ? "on" : "off", what[mode], passes[mode], sent[mode], restored[mode],
                         passes[0], sent[0]);
                // the fence rides on a command buffer of its own: one commit a frame
                check(passes[mode] == passes[0] && sent[mode] == sent[0] + (mode == 3 ? 20 : 0) &&
                      restored[mode] == 0 && glGetError() == GL_NO_ERROR, msg);
            }
        }

        // frames that also write FRONT reuse the window's spare textures: once
        // warm, a frame allocates only while the present queue still holds
        // the spares, a handful at most -- not one a frame, as it leaked once
        {
            static const unsigned char blue[4] = { 0, 0, 255 };
            GLuint made = 0;

            glDisable(GL_SCISSOR_TEST);
            for (int i = 0; i < 110; i++)
            {
                if (i == 10)
                    made = drawBuffersMade();
                glDrawBuffer(GL_BACK);
                glClear(GL_COLOR_BUFFER_BIT);
                glDrawBuffer(GL_FRONT);
                setColour(blue);
                glDrawArrays(GL_TRIANGLES, 0, 3);
                glDrawBuffer(GL_BACK);
                glfwSwapBuffers(win);
            }
            made = drawBuffersMade() - made;
            check(made <= 4 && glGetError() == GL_NO_ERROR,
                  interval ? "with vsync on, 100 frames writing FRONT allocate at most a few window textures"
                           : "with vsync off, 100 frames writing FRONT allocate at most a few window textures");
            if (made)
                printf("    %u window textures made in 100 frames\n", made);
        }
    }

    glfwSwapInterval(1);
    glDeleteProgram(prog);
    glDeleteVertexArrays(1, &vao);
    glfwDestroyWindow(win);
}

/* ---------- MGL_RENDER_SCALE ---------- */

// The factor the library applies for MGL_RENDER_SCALE, and its rounding
static float scaleFrom(const char *v)
{
    char *end = NULL;
    double f = v && *v ? strtod(v, &end) : 1.0;

    return v && *v && end != v && *end == 0 && f >= 0.5 && f < 1.0 ? (float)f : 1.0f;
}

static int scaledSide(int n, float f)
{
    int m = (int)((double)n * f + 0.5);

    return f >= 1.0f ? n : m < 1 ? 1 : m;
}

// the window's size in pixels: what its drawable is
static void windowPixels(GLFWwindow *win, int *w, int *h)
{
    int ww, wh;
    float xs, ys;

    glfwGetWindowSize(win, &ww, &wh);
    glfwGetWindowContentScale(win, &xs, &ys);
    *w = (int)(ww * xs + 0.5f);
    *h = (int)(wh * ys + 0.5f);
}

// GLFW_SCALE_FRAMEBUFFER for the windows windowWithScale makes: on (Retina
// resolution, GLFW's default) unless this is set
static int g_scaleHintOff;
// GLFW_TRANSPARENT_FRAMEBUFFER for them, when set
static int g_transparentHint;

// A window made with MGL_RENDER_SCALE (and MGL_RENDER_SCALE_FILTER) set as
// given while it is made, and the environment as it was afterwards: the
// library reads them only as a context is made
static GLFWwindow *windowWithScale(const char *scale, const char *filter, int w, int h)
{
    const char *names[2] = { "MGL_RENDER_SCALE", "MGL_RENDER_SCALE_FILTER" }, *want[2] = { scale, filter };
    char *was[2];
    GLFWwindow *win;

    for (int i = 0; i < 2; i++)
    {
        const char *v = getenv(names[i]);

        was[i] = v ? strdup(v) : NULL;
        if (want[i])
            setenv(names[i], want[i], 1);
        else
            unsetenv(names[i]);
    }

    glfwDefaultWindowHints();
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GLFW_TRUE);
    glfwWindowHint(GLFW_SCALE_FRAMEBUFFER, g_scaleHintOff ? GLFW_FALSE : GLFW_TRUE);
    glfwWindowHint(GLFW_TRANSPARENT_FRAMEBUFFER, g_transparentHint ? GLFW_TRUE : GLFW_FALSE);
    win = glfwCreateWindow(w, h, "MooGL render scale", NULL, NULL);

    for (int i = 0; i < 2; i++)
    {
        if (was[i])
            setenv(names[i], was[i], 1);
        else
            unsetenv(names[i]);
        free(was[i]);
    }

    return win;
}

// What the window was shown, through MGL_TEST_SHOWN_TEXTURE: the drawable is
// framebuffer-only and cannot be read, so the library draws each frame shown
// into this texture too, the same way, at the window's size in pixels
typedef struct { GLuint tex, fbo; int w, h; } Shown;

static void shownMake(Shown *s, GLFWwindow *win)
{
    windowPixels(win, &s->w, &s->h);
    glGenTextures(1, &s->tex);
    glBindTexture(GL_TEXTURE_2D, s->tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, s->w, s->h, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
    glGenFramebuffers(1, &s->fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, s->fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, s->tex, 0);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    MGLset(NULL, MGL_TEST_SHOWN_TEXTURE, s->tex);
}

static void shownFree(Shown *s)
{
    MGLset(NULL, MGL_TEST_SHOWN_TEXTURE, 0);
    glDeleteFramebuffers(1, &s->fbo);
    glDeleteTextures(1, &s->tex);
}

// a pixel of the window as shown, x from its left and y from its TOP
static void shownPixel(const Shown *s, int x, int y, unsigned char out[4])
{
    glBindFramebuffer(GL_READ_FRAMEBUFFER, s->fbo);
    glReadPixels(x, y, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, out);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
}

// green in the framebuffer's lower-left quarter, red elsewhere
static void quarterFrame(int w, int h)
{
    glDisable(GL_SCISSOR_TEST);
    glClearColor(1, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glEnable(GL_SCISSOR_TEST);
    glScissor(0, 0, w / 2, h / 2);
    glClearColor(0, 1, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glDisable(GL_SCISSOR_TEST);
}

// the window shows quarterFrame at its full size: green lower left, to its corner
static int shownQuarter(const Shown *s)
{
    unsigned char ll[4], ul[4], lr[4], ur[4], corner[4], far[4];

    shownPixel(s, s->w / 4, 3 * s->h / 4, ll);
    shownPixel(s, s->w / 4, s->h / 4, ul);
    shownPixel(s, 3 * s->w / 4, 3 * s->h / 4, lr);
    shownPixel(s, 3 * s->w / 4, s->h / 4, ur);
    shownPixel(s, 0, s->h - 1, corner);
    shownPixel(s, s->w - 1, 0, far);
    return green(ll) && red(ul) && red(lr) && red(ur) && green(corner) && red(far);
}

// across the green-red edge of quarterFrame, the window shows colours between
// the two: the edge was filtered as it was upscaled, not repeated pixels
static int shownEdgeFiltered(const Shown *s)
{
    unsigned char p[4];

    for (int x = s->w / 2 - 8; x <= s->w / 2 + 8; x++)
    {
        shownPixel(s, x, 3 * s->h / 4, p);
        if (p[0] > 30 && p[0] < 225 && p[1] > 30 && p[1] < 225)
            return 1;
    }
    return 0;
}

static int g_fbw, g_fbh;

static void onFramebufferSize(GLFWwindow *win, int w, int h)
{
    (void)win;
    g_fbw = w;
    g_fbh = h;
}

// Window textures and MetalFX scalers made over six frames of win, after
// three to settle: a window that keeps its size makes none. A spare made at
// the wrong size never matches, and then every swap made a new window-sized
// texture.
static void steadyFrames(GLFWwindow *win, GLuint *buffers, GLuint *scalers)
{
    int w, h;
    GLuint b0, s0;

    glfwGetFramebufferSize(win, &w, &h);
    for (int i = 0; i < 3; i++)
    {
        quarterFrame(w, h);
        glfwSwapBuffers(win);
    }
    glFinish();
    b0 = stat(MGL_STAT_DRAW_BUFFERS_MADE);
    s0 = stat(MGL_STAT_UPSCALERS_MADE);
    for (int i = 0; i < 6; i++)
    {
        quarterFrame(w, h);
        glfwSwapBuffers(win);
    }
    glFinish();
    *buffers = stat(MGL_STAT_DRAW_BUFFERS_MADE) - b0;
    *scalers = stat(MGL_STAT_UPSCALERS_MADE) - s0;
}

// Makes win's layer non-opaque, as it is for a window that asked for a
// transparent framebuffer: alpha there shows what is behind the window.
// Through the Objective-C runtime, which every Cocoa process has loaded.
static int layerNotOpaque(GLFWwindow *win)
{
    void *(*cocoaWindow)(GLFWwindow *) = (void *(*)(GLFWwindow *))dlsym(RTLD_DEFAULT, "glfwGetCocoaWindow");
    void *msg = dlsym(RTLD_DEFAULT, "objc_msgSend");
    void *(*sel)(const char *) = (void *(*)(const char *))dlsym(RTLD_DEFAULT, "sel_registerName");
    void *(*send)(void *, void *) = (void *(*)(void *, void *))msg;
    void (*sendBool)(void *, void *, signed char) = (void (*)(void *, void *, signed char))msg;
    void *view, *layer;

    if (!cocoaWindow || !msg || !sel)
        return 0;
    view = send(cocoaWindow(win), sel("contentView"));
    layer = view ? send(view, sel("layer")) : NULL;
    if (!layer)
        return 0;
    sendBool(layer, sel("setOpaque:"), 0);
    return 1;
}

enum { RS_PASSES, RS_COMMITS, RS_SHOWN, RS_MADE, RS_WAITS, RS_UPSCALED, RS_STATES, RS_N };

// Three frames of a clear and a draw at swap interval 1 in a new window, and
// what they cost; the counters a frame moves, from the context's start
static void scaleFrames(GLFWwindow *win, GLuint stats[RS_N], int fb[2], GLint vp[4])
{
    static const int which[RS_N] = { MGL_STAT_RENDER_PASSES, MGL_STAT_COMMITS, MGL_STAT_FRAMES_PRESENTED,
                                     MGL_STAT_DRAW_BUFFERS_MADE, MGL_STAT_GPU_WAITS, MGL_STAT_FRAMES_UPSCALED,
                                     MGL_STAT_ENCODER_STATE_SETS };
    GLuint prog, vao;

    glfwMakeContextCurrent(win);
    glfwSwapInterval(1);
    glfwGetFramebufferSize(win, &fb[0], &fb[1]);
    glGetIntegerv(GL_VIEWPORT, vp);
    prog = program();
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glUseProgram(prog);
    for (int frame = 0; frame < 3; frame++)
    {
        glClearColor(1, 0, 0, 1);
        glClear(GL_COLOR_BUFFER_BIT);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        glfwSwapBuffers(win);
    }
    glFinish();
    for (int i = 0; i < RS_N; i++)
        stats[i] = stat(which[i]);
    glDeleteVertexArrays(1, &vao);
    glDeleteProgram(prog);
}

// MGL_RENDER_SCALE=<f>: the window's default framebuffer is f times the
// window's size in pixels; everything GL shows of it agrees with the size
// GLFW reports; each frame is upscaled into the window at its full size.
// Unset, and at 1, nothing changes.
static void renderScale(GLFWwindow *main_window)
{
    int mw, mh, pw, ph;

    glfwGetFramebufferSize(main_window, &mw, &mh);

    // unset and 1: the window's size, and the same work frame for frame
    {
        GLFWwindow *off = windowWithScale(NULL, NULL, 200, 150), *one = windowWithScale("1", NULL, 200, 150);
        GLuint s0[RS_N] = { 0 }, s1[RS_N] = { 0 };
        int f0[2] = { 0 }, f1[2] = { 0 };
        GLint v0[4] = { 0 }, v1[4] = { 0 };

        check(off && one, "windows with MGL_RENDER_SCALE unset and 1");
        if (off && one)
        {
            scaleFrames(off, s0, f0, v0);
            scaleFrames(one, s1, f1, v1);
            windowPixels(off, &pw, &ph);
            check(f0[0] == pw && f0[1] == ph && f1[0] == pw && f1[1] == ph &&
                  v0[2] == pw && v0[3] == ph && v1[2] == pw && v1[3] == ph,
                  "unset and at 1, the framebuffer and first viewport are the window's size in pixels");
            check(!memcmp(s0, s1, sizeof s0) && s0[RS_UPSCALED] == 0 && s0[RS_SHOWN] >= 3,
                  "unset and at 1, three frames cost the same passes, commits, buffers, waits and state sets");
            printf("    passes, commits, shown, buffers made, waits, upscaled, state sets: unset");
            for (int i = 0; i < RS_N; i++)
                printf(" %u", s0[i]);
            printf("; at 1");
            for (int i = 0; i < RS_N; i++)
                printf(" %u", s1[i]);
            printf("\n");

            GLuint made = 0, scalers = 0;

            glfwMakeContextCurrent(off);
            steadyFrames(off, &made, &scalers);
            check(made == 0 && scalers == 0, "unset, steady frames make no window texture and no scaler");
            glfwMakeContextCurrent(main_window);
        }
        if (off)
            glfwDestroyWindow(off);
        if (one)
            glfwDestroyWindow(one);
    }

    for (int vsync = 1; vsync >= 0; vsync--)
    for (int linear = 0; linear < 2; linear++)
    {
        GLFWwindow *win = windowWithScale("0.5", linear ? "linear" : NULL, 200, 150);
        const char *how = linear ? (vsync ? "bilinear, vsync on" : "bilinear, vsync off")
                                 : (vsync ? "MetalFX, vsync on" : "MetalFX, vsync off");
        char what[256];
        int w = 0, h = 0, ok;
        GLint vp[4] = { 0 }, sc[4] = { 0 };
        unsigned char a[4], b[4];
        GLuint up0, up1, prog, vao;
        Shown shown;

        check(win != NULL, "a window with MGL_RENDER_SCALE=0.5");
        if (!win)
            continue;

        glfwMakeContextCurrent(win);
        glfwSwapInterval(vsync);
        glfwSetFramebufferSizeCallback(win, onFramebufferSize);
        glfwGetFramebufferSize(win, &w, &h);
        windowPixels(win, &pw, &ph);
        glGetIntegerv(GL_VIEWPORT, vp);
        glGetIntegerv(GL_SCISSOR_BOX, sc);
        snprintf(what, sizeof what, "%s: the framebuffer is half the window's %dx%d pixels (%dx%d), and so are the first viewport and scissor box",
                 how, pw, ph, w, h);
        check(w == scaledSide(pw, 0.5f) && h == scaledSide(ph, 0.5f) &&
              vp[2] == w && vp[3] == h && sc[2] == w && sc[3] == h, what);

        // gl_FragCoord and glReadPixels count the smaller framebuffer's pixels
        prog = programOf(vs, "#version 330 core\nout vec4 o;\n"
                             "void main() { o = vec4(gl_FragCoord.xy / 255.0, 0.0, 1.0); }\n");
        glGenVertexArrays(1, &vao);
        glBindVertexArray(vao);
        glUseProgram(prog);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        pixel(w - 1, h - 1, a);
        snprintf(what, sizeof what, "%s: a full-window draw ends at gl_FragCoord (%d.5, %d.5), read back there", how, w - 1, h - 1);
        check(a[0] >= w - 1 && a[0] <= w && a[1] >= h - 1 && a[1] <= h, what);
        glDeleteVertexArrays(1, &vao);
        glDeleteProgram(prog);

        // the frame reaches the window upscaled to the window's size
        shownMake(&shown, win);
        up0 = stat(MGL_STAT_FRAMES_UPSCALED);
        quarterFrame(w, h);
        glfwSwapBuffers(win);
        glFinish();
        up1 = stat(MGL_STAT_FRAMES_UPSCALED);
        snprintf(what, sizeof what, "%s: the window shows the frame at its full %dx%d pixels, edges filtered", how, pw, ph);
        check(shownQuarter(&shown) && shownEdgeFiltered(&shown), what);
        snprintf(what, sizeof what, linear ? "%s: no frame went through MetalFX" : "%s: the frame went through MetalFX's spatial scaler", how);
        check(linear ? up1 == up0 : up1 == up0 + 1, what);

        // the front buffer, and copies out of the window, are the smaller size
        {
            GLuint fbo, tex;
            unsigned char f[2][4], bl[2][4], cp[2][4];

            glReadBuffer(GL_FRONT);
            pixel(1, 1, f[0]);
            pixel(w - 1, h - 1, f[1]);
            glReadBuffer(GL_BACK);

            glGenTextures(1, &tex);
            glBindTexture(GL_TEXTURE_2D, tex);
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
            glGenFramebuffers(1, &fbo);
            glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fbo);
            glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
            glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
            glReadBuffer(GL_FRONT);
            glBlitFramebuffer(0, 0, w, h, 0, 0, w, h, GL_COLOR_BUFFER_BIT, GL_NEAREST);
            glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo);
            pixel(1, 1, bl[0]);
            pixel(w - 1, h - 1, bl[1]);
            glBindFramebuffer(GL_FRAMEBUFFER, 0);
            glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 0, 0, w, h);
            glReadBuffer(GL_BACK);
            glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo);
            pixel(1, 1, cp[0]);
            pixel(w - 1, h - 1, cp[1]);
            glBindFramebuffer(GL_FRAMEBUFFER, 0);
            glDeleteFramebuffers(1, &fbo);
            glDeleteTextures(1, &tex);
            snprintf(what, sizeof what, "%s: GL_FRONT, a blit and a copy out of the window hold the frame at %dx%d", how, w, h);
            check(green(f[0]) && red(f[1]) && green(bl[0]) && red(bl[1]) && green(cp[0]) && red(cp[1]) &&
                  glGetError() == GL_NO_ERROR, what);
        }
        shownFree(&shown);

        // a resize: the reported size, the framebuffer and the window follow
        g_fbw = g_fbh = 0;
        glfwSetWindowSize(win, 260, 180);
        for (int i = 0; i < 5; i++)
            glfwPollEvents();
        glfwGetFramebufferSize(win, &w, &h);
        windowPixels(win, &pw, &ph);
        snprintf(what, sizeof what, "%s: after a resize to %dx%d pixels, GLFW reports and calls back with %dx%d",
                 how, pw, ph, w, h);
        check(w == scaledSide(pw, 0.5f) && h == scaledSide(ph, 0.5f) && g_fbw == w && g_fbh == h, what);
        shownMake(&shown, win);
        glViewport(0, 0, w, h);
        quarterFrame(w, h);
        pixel(w - 1, h - 1, a);
        pixel(w / 4, h / 4, b);
        glfwSwapBuffers(win);
        glFinish();
        ok = shownQuarter(&shown) && red(a) && green(b);
        snprintf(what, sizeof what, "%s: and the next frame draws %dx%d and shows at %dx%d", how, w, h, pw, ph);
        check(ok, what);
        shownFree(&shown);

        {
            GLuint made = 0, scalers = 0;

            steadyFrames(win, &made, &scalers);
            snprintf(what, sizeof what, "%s: six steady frames make no window texture (%u made) and no scaler (%u made)",
                     how, made, scalers);
            check(made == 0 && scalers == 0, what);
        }
        check(glGetError() == GL_NO_ERROR, "no GL errors with the render scale");

        glfwMakeContextCurrent(main_window);
        glfwDestroyWindow(win);
    }

    // MetalFX's scaler cannot be made (MetalFX missing, or the scaler fails):
    // the frames are upscaled bilinearly, and the scaler is tried once for a
    // size, not again every frame, until the size changes. The switch acts
    // when a scaler is next made, so the window takes a new size after it.
    for (GLuint fails = 1; fails <= 2; fails++)
    {
        GLFWwindow *win = windowWithScale("0.5", NULL, 200, 150);
        const char *how = fails == 1 ? "MetalFX missing" : "the scaler fails";
        char what[256];
        GLuint tried0, up0, tried1, up1, tried2, shown0;
        int w, h;
        Shown shown;

        check(win != NULL, "a window with MGL_RENDER_SCALE=0.5");
        if (!win)
            continue;
        glfwMakeContextCurrent(win);
        glfwSwapInterval(1);
        MGLset(NULL, MGL_TEST_UPSCALER_FAILS, fails);
        glfwSetWindowSize(win, 240, 170);
        for (int i = 0; i < 5; i++)
            glfwPollEvents();
        glfwGetFramebufferSize(win, &w, &h);
        glViewport(0, 0, w, h);
        shownMake(&shown, win);
        tried0 = stat(MGL_STAT_UPSCALERS_MADE);
        up0 = stat(MGL_STAT_FRAMES_UPSCALED);
        shown0 = stat(MGL_STAT_FRAMES_PRESENTED);
        for (int i = 0; i < 4; i++)
        {
            quarterFrame(w, h);
            glfwSwapBuffers(win);
        }
        glFinish();
        tried1 = stat(MGL_STAT_UPSCALERS_MADE);
        up1 = stat(MGL_STAT_FRAMES_UPSCALED);
        snprintf(what, sizeof what, "%s: four frames (%u shown) try the scaler once (%u tries) and show bilinearly at full size",
                 how, stat(MGL_STAT_FRAMES_PRESENTED) - shown0, tried1 - tried0);
        check(tried1 - tried0 == 1 && up1 == up0 && shownQuarter(&shown) && shownEdgeFiltered(&shown), what);
        shownFree(&shown);

        glfwSetWindowSize(win, 260, 180);
        for (int i = 0; i < 5; i++)
            glfwPollEvents();
        glfwGetFramebufferSize(win, &w, &h);
        glViewport(0, 0, w, h);
        for (int i = 0; i < 3; i++)
        {
            quarterFrame(w, h);
            glfwSwapBuffers(win);
        }
        glFinish();
        tried2 = stat(MGL_STAT_UPSCALERS_MADE);
        snprintf(what, sizeof what, "%s: a new size tries it once more (%u tries)", how, tried2 - tried1);
        check(tried2 - tried1 == 1, what);
        MGLset(NULL, MGL_TEST_UPSCALER_FAILS, 0);
        check(glGetError() == GL_NO_ERROR, "no GL errors when the scaler cannot be made");
        glfwMakeContextCurrent(main_window);
        glfwDestroyWindow(win);
    }

    // a layer that is not opaque shows alpha, which MetalFX does not keep (it
    // writes 1): such a window is upscaled bilinearly, alpha and all
    {
        GLFWwindow *win;
        unsigned char p[4] = { 0 };
        GLuint up0, up1;
        int w, h, made;
        Shown shown;

        g_transparentHint = 1;
        win = windowWithScale("0.5", NULL, 200, 150);
        g_transparentHint = 0;
        check(win != NULL, "a transparent window with MGL_RENDER_SCALE=0.5");
        if (win)
        {
            glfwMakeContextCurrent(win);
            made = layerNotOpaque(win);
            check(made, "the window's layer made non-opaque");
            glfwGetFramebufferSize(win, &w, &h);
            shownMake(&shown, win);
            up0 = stat(MGL_STAT_FRAMES_UPSCALED);
            glClearColor(0.25f, 0.5f, 0.75f, 0.5f);
            glClear(GL_COLOR_BUFFER_BIT);
            glfwSwapBuffers(win);
            glFinish();
            up1 = stat(MGL_STAT_FRAMES_UPSCALED);
            shownPixel(&shown, shown.w / 2, shown.h / 2, p);
            {
                char what[256];

                snprintf(what, sizeof what, "a window whose layer is not opaque shows alpha %u for 0.5 (%u frames through MetalFX)",
                         p[3], up1 - up0);
                check(made && p[3] >= 126 && p[3] <= 130 && up1 == up0, what);
            }
            shownFree(&shown);
            glfwMakeContextCurrent(main_window);
            glfwDestroyWindow(win);
        }
    }

    // GLFW_SCALE_FRAMEBUFFER off: the window is drawn at its size in points,
    // and GLFW reports that size (scaled or not); it reported the Retina
    // backing size, twice what the library draws, before
    g_scaleHintOff = 1;
    for (int scaled = 0; scaled < 2; scaled++)
    {
        GLFWwindow *win = windowWithScale(scaled ? "0.5" : NULL, NULL, 160, 120);
        char what[256];
        int w = 0, h = 0, ww = 0, wh = 0;
        GLint vp[4] = { 0 };
        unsigned char a[4] = { 0 };
        GLuint prog, vao;

        check(win != NULL, "a window with GLFW_SCALE_FRAMEBUFFER off");
        if (!win)
            continue;
        glfwMakeContextCurrent(win);
        glfwGetFramebufferSize(win, &w, &h);
        glfwGetWindowSize(win, &ww, &wh);
        glGetIntegerv(GL_VIEWPORT, vp);
        prog = programOf(vs, "#version 330 core\nout vec4 o;\n"
                             "void main() { o = vec4(gl_FragCoord.xy / 255.0, 0.0, 1.0); }\n");
        glGenVertexArrays(1, &vao);
        glBindVertexArray(vao);
        glUseProgram(prog);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        pixel(w - 1, h - 1, a);
        glDeleteVertexArrays(1, &vao);
        glDeleteProgram(prog);
        snprintf(what, sizeof what, "Retina off%s: a %dx%d-point window reports %dx%d, its first viewport is %dx%d, "
                 "and gl_FragCoord ends at %u,%u", scaled ? ", at 0.5" : "", ww, wh, w, h, vp[2], vp[3], a[0], a[1]);
        check(w == scaledSide(ww, scaled ? 0.5f : 1.0f) && h == scaledSide(wh, scaled ? 0.5f : 1.0f) &&
              vp[2] == w && vp[3] == h && a[0] >= w - 1 && a[0] <= w && a[1] >= h - 1 && a[1] <= h, what);
        glfwMakeContextCurrent(main_window);
        glfwDestroyWindow(win);
    }
    g_scaleHintOff = 0;

    // the first window kept its own size
    glfwMakeContextCurrent(main_window);
    {
        int w, h;

        glfwGetFramebufferSize(main_window, &w, &h);
        check(w == mw && h == mh, "another window's render scale leaves this one's size alone");
    }
}

typedef struct {
    GLFWwindow *window;
    GLuint prog;
    unsigned char px[4];
} SharedDraw;

// the shared window's context, current on this thread only
static void *drawShared(void *arg)
{
    SharedDraw *job = (SharedDraw *)arg;
    GLuint vao;
    int w, h;

    glfwMakeContextCurrent(job->window);
    glfwGetFramebufferSize(job->window, &w, &h);
    glViewport(0, 0, w, h);
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glUseProgram(job->prog);
    glClearColor(1, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glReadPixels(w / 2, h / 2, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, job->px);
    glDeleteVertexArrays(1, &vao);
    glfwMakeContextCurrent(NULL);
    return NULL;
}

int main(void)
{
    unsigned char a[4], b[4];
    int w, h;

    // AppKit's application object; the toolkit has to be the one to make it
    void **app = (void **)dlsym(RTLD_DEFAULT, "NSApp");
    check(app == NULL || *app == NULL, "loading MooGL leaves the application object to the toolkit");

    if (!glfwInit())
        return 77;

    // what most Mac code asks for; MooGL answers with 4.6
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GLFW_TRUE);

    GLFWwindow *window = glfwCreateWindow(320, 240, "MooGL window test", NULL, NULL);
    check(window != NULL, "a 3.3 core request makes a context");
    if (!window) {
        glfwTerminate();
        return 1;
    }

    glfwMakeContextCurrent(window);
    glfwGetFramebufferSize(window, &w, &h);
    printf("  framebuffer %dx%d, %s\n", w, h, glGetString(GL_VERSION));
    check(!strncmp((const char *)glGetString(GL_VERSION), "4.6", 3), "and gets 4.6");

    // the window's size in pixels, times MGL_RENDER_SCALE when the
    // environment sets it, and so is the viewport it starts with
    {
        float f = scaleFrom(getenv("MGL_RENDER_SCALE"));
        int pw, ph;
        GLint vp[4] = { 0 };

        windowPixels(window, &pw, &ph);
        glGetIntegerv(GL_VIEWPORT, vp);
        printf("  window %dx%d pixels, render scale %g\n", pw, ph, f);
        check(w == scaledSide(pw, f) && h == scaledSide(ph, f) && vp[2] == w && vp[3] == h,
              "the framebuffer is the window's size in pixels times MGL_RENDER_SCALE, and so is the first viewport");
    }

    GLuint prog = program();
    GLuint vao;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glUseProgram(prog);

    // no glViewport call: the viewport starts as the whole framebuffer, in pixels
    glClearColor(1, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    pixel(w - 1, h - 1, a);
    pixel(0, 0, b);
    check(green(a) && green(b), "a draw with the default viewport covers the whole framebuffer");
    glfwSwapBuffers(window);

    // GLFW asks for 8 stencil bits by default; mark the left half and draw where it is set
    glViewport(0, 0, w, h);
    glClearStencil(0);
    glClear(GL_COLOR_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
    glEnable(GL_SCISSOR_TEST);
    glScissor(0, 0, w / 2, h);
    glClearStencil(1);
    glClear(GL_STENCIL_BUFFER_BIT);
    glDisable(GL_SCISSOR_TEST);
    glEnable(GL_STENCIL_TEST);
    glStencilFunc(GL_EQUAL, 1, 0xff);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glDisable(GL_STENCIL_TEST);
    pixel(w / 4, h / 2, a);
    pixel(3 * w / 4, h / 2, b);
    check(green(a) && red(b), "the window framebuffer has a stencil buffer");
    glfwSwapBuffers(window);

    // a scissor box set in one frame still holds in the next
    glScissor(0, 0, w / 2, h);
    glfwSwapBuffers(window);
    glDisable(GL_SCISSOR_TEST);
    glClearColor(1, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glEnable(GL_SCISSOR_TEST);
    glClearColor(0, 1, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glDisable(GL_SCISSOR_TEST);
    pixel(w / 4, h / 2, a);
    pixel(3 * w / 4, h / 2, b);
    check(green(a) && red(b), "the scissor box carries over to the next frame");
    glfwSwapBuffers(window);

    // a frame of clear, draw and swap is one render pass
    {
        GLuint before = 0, after = 0;

        glClearColor(0, 0, 0, 1);
        glClear(GL_COLOR_BUFFER_BIT);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        glfwSwapBuffers(window);

        MGLget(NULL, MGL_STAT_RENDER_PASSES, &before);
        for (int frame = 0; frame < 3; frame++)
        {
            glClear(GL_COLOR_BUFFER_BIT);
            glDrawArrays(GL_TRIANGLES, 0, 3);
            glfwSwapBuffers(window);
        }
        MGLget(NULL, MGL_STAT_RENDER_PASSES, &after);
        check(after - before == 3, "a clear, a draw and a swap make one render pass");

        // GL_BACK is what double-buffered code draws to; a swap still presents
        glDrawBuffer(GL_BACK);
        MGLget(NULL, MGL_STAT_FRAMES_PRESENTED, &before);
        for (int frame = 0; frame < 3; frame++)
        {
            glClear(GL_COLOR_BUFFER_BIT);
            glDrawArrays(GL_TRIANGLES, 0, 3);
            glfwSwapBuffers(window);
        }
        MGLget(NULL, MGL_STAT_FRAMES_PRESENTED, &after);
        check(after - before == 3, "with glDrawBuffer(GL_BACK) every swap shows the frame");
    }

    // with vsync on, the frame's work goes to the GPU before the swap waits for
    // a drawable: one command buffer for the frame, one for the present
    {
        GLuint before = 0, after = 0, shown0 = 0, shown1 = 0;
        unsigned char f[4], k[4];

        glfwSwapInterval(1);
        glClearColor(1, 0, 0, 1);
        glClear(GL_COLOR_BUFFER_BIT);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        glfwSwapBuffers(window);

        MGLget(NULL, MGL_STAT_COMMITS, &before);
        for (int frame = 0; frame < 3; frame++)
        {
            glClear(GL_COLOR_BUFFER_BIT);
            glDrawArrays(GL_TRIANGLES, 0, 3);
            glfwSwapBuffers(window);
        }
        MGLget(NULL, MGL_STAT_COMMITS, &after);
        check(after - before == 6, "with vsync on, a swap commits the frame, then the present");

        glReadBuffer(GL_FRONT);
        pixel(w / 2, h / 2, f);
        glReadBuffer(GL_BACK);
        pixel(w / 2, h / 2, k);
        check(green(f) && green(k), "after a swap, GL_FRONT and GL_BACK read back the frame drawn");

        // a swap with nothing drawn since the last one still shows a frame
        MGLget(NULL, MGL_STAT_FRAMES_PRESENTED, &shown0);
        glfwSwapBuffers(window);
        glfwSwapBuffers(window);
        MGLget(NULL, MGL_STAT_FRAMES_PRESENTED, &shown1);
        glReadBuffer(GL_FRONT);
        pixel(w / 2, h / 2, f);
        glReadBuffer(GL_BACK);
        pixel(w / 2, h / 2, k);
        check(shown1 - shown0 == 2 && green(f) && green(k) && glGetError() == GL_NO_ERROR,
              "a swap with no draws shows a frame and keeps the last one's pixels");
    }

    // a blit into the window over part of it leaves the rest; over all of it,
    // replaces everything -- and either survives the present
    {
        GLuint fbo, tex;
        unsigned char l[4], r[4];

        glGenTextures(1, &tex);
        glBindTexture(GL_TEXTURE_2D, tex);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 64, 64, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
        glGenFramebuffers(1, &fbo);
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
        glClearColor(0, 1, 0, 1);
        glClear(GL_COLOR_BUFFER_BIT);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glClearColor(1, 0, 0, 1);
        glClear(GL_COLOR_BUFFER_BIT);

        glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo);
        glBlitFramebuffer(0, 0, 64, 64, 0, 0, w / 2, h, GL_COLOR_BUFFER_BIT, GL_NEAREST);
        glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
        pixel(w / 4, h / 2, l);
        pixel(3 * w / 4, h / 2, r);
        check(green(l) && red(r), "a blit over half the window leaves the other half");
        glfwSwapBuffers(window);
        glReadBuffer(GL_FRONT);
        pixel(w / 4, h / 2, l);
        pixel(3 * w / 4, h / 2, r);
        check(green(l) && red(r), "and the swap shows both halves");

        glClear(GL_COLOR_BUFFER_BIT);
        glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo);
        glBlitFramebuffer(0, 0, 64, 64, 0, 0, w, h, GL_COLOR_BUFFER_BIT, GL_NEAREST);
        glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
        glfwSwapBuffers(window);
        pixel(0, 0, l);
        pixel(w - 1, h - 1, r);
        check(green(l) && green(r), "a blit over the whole window replaces all of it");

        glDeleteFramebuffers(1, &fbo);
        glDeleteTextures(1, &tex);
    }

    // with vsync off a swap does not wait for the screen: 240 frames at 120 Hz
    // would take 2 s
    {
        double start;

        glfwSwapInterval(0);
        start = glfwGetTime();
        for (int i = 0; i < 240; i++)
        {
            glClear(GL_COLOR_BUFFER_BIT);
            glfwSwapBuffers(window);
        }
        glFinish();
        check(glfwGetTime() - start < 1.0, "with vsync off, swaps are not paced to the display");
        glfwSwapInterval(1);
    }

    // but they are paced to the GPU: with frames the GPU takes longer over
    // than the CPU, a swap waits once two are queued (MGL_FRAME_LATENCY), as a
    // driver's does. Without it a program streaming through unsynchronized
    // buffer maps overwrote vertices of frames not drawn yet.
    {
        static const char *slow_fs =
            "#version 330 core\n"
            "out vec4 c;\n"
            "uniform int n;\n"
            "void main() {\n"
            "    float a = gl_FragCoord.x * 0.001;\n"
            "    for (int i = 0; i < n; i++) a = fract(sin(a * 12.9898 + float(i)) * 43758.5453);\n"
            "    c = vec4(a, 0.0, 0.0, 1.0);\n"
            "}\n";
        GLuint slow = programOf(vs, slow_fs), most = 0, waits = 0, waited = 0, vao;
        GLint prevVao = 0, prevProg = 0;

        glGetIntegerv(GL_VERTEX_ARRAY_BINDING, &prevVao);
        glGetIntegerv(GL_CURRENT_PROGRAM, &prevProg);
        glGenVertexArrays(1, &vao);
        glBindVertexArray(vao);
        glUseProgram(slow);
        glUniform1i(glGetUniformLocation(slow, "n"), 4000);
        MGLget(NULL, MGL_STAT_FRAME_LATENCY_WAITS, &waited);
        glfwSwapInterval(0);
        for (int i = 0; i < 8; i++)
        {
            glDrawArrays(GL_TRIANGLES, 0, 3);
            glfwSwapBuffers(window);
        }
        MGLget(NULL, MGL_STAT_FRAMES_IN_FLIGHT_MAX, &most);
        MGLget(NULL, MGL_STAT_FRAME_LATENCY_WAITS, &waits);
        glFinish();
        check(most >= 1 && most <= 2 && waits > waited, "with vsync off, swaps keep at most two frames on the GPU");
        if (most > 2 || waits == waited)
            printf("  %u frames on the GPU at once, %u swaps waited\n", most, waits - waited);
        glfwSwapInterval(1);
        glUseProgram(prevProg);
        glBindVertexArray(prevVao);
        glDeleteProgram(slow);
        glDeleteVertexArrays(1, &vao);
    }

    // after a swap, with vsync on and off, every way of reading the default
    // framebuffer still returns the frame drawn: the window's drawable is only
    // ever drawn into, so none of these may read it
    for (int interval = 1; interval >= 0; interval--)
    {
        GLuint fbo, tex;
        unsigned char f[2][4], k[2][4], bl[2][4], cp[2][4];
        int x[2] = { w / 4, 3 * w / 4 };

        glfwSwapInterval(interval);
        glClearColor(1, 0, 0, 1);
        glClear(GL_COLOR_BUFFER_BIT);
        glEnable(GL_SCISSOR_TEST);
        glScissor(0, 0, w / 2, h);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        glDisable(GL_SCISSOR_TEST);
        glfwSwapBuffers(window);

        for (int i = 0; i < 2; i++)
        {
            glReadBuffer(GL_FRONT);
            pixel(x[i], h / 2, f[i]);
            glReadBuffer(GL_BACK);
            pixel(x[i], h / 2, k[i]);
        }

        glGenTextures(1, &tex);
        glBindTexture(GL_TEXTURE_2D, tex);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
        glGenFramebuffers(1, &fbo);
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
        glClearColor(0, 0, 1, 1);
        glClear(GL_COLOR_BUFFER_BIT);

        // the default framebuffer blitted into an FBO
        glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
        glReadBuffer(GL_BACK);
        glBlitFramebuffer(0, 0, w, h, 0, 0, w, h, GL_COLOR_BUFFER_BIT, GL_NEAREST);
        glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo);
        for (int i = 0; i < 2; i++)
            pixel(x[i], h / 2, bl[i]);

        // and copied into a texture
        glClear(GL_COLOR_BUFFER_BIT);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glReadBuffer(GL_FRONT);
        glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 0, 0, w, h);
        glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo);
        for (int i = 0; i < 2; i++)
            pixel(x[i], h / 2, cp[i]);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glReadBuffer(GL_FRONT);

        glDeleteFramebuffers(1, &fbo);
        glDeleteTextures(1, &tex);

        // with MGL_SWAP_UNDEFINED, BACK (and a blit out of it) is undefined after the swap
        check(green(f[0]) && red(f[1]) && (!backKept() || (green(k[0]) && red(k[1]) && green(bl[0]) && red(bl[1]))) &&
              green(cp[0]) && red(cp[1]) && glGetError() == GL_NO_ERROR,
              interval ? "after a vsync swap, GL_FRONT, GL_BACK, a blit and a copy from the window read the frame"
                       : "after a vsync-off swap, GL_FRONT, GL_BACK, a blit and a copy from the window read the frame");
    }
    glfwSwapInterval(1);

    check(glGetError() == GL_NO_ERROR, "no GL errors");

    backBufferFrames();
    layerOpacity();
    glfwMakeContextCurrent(window);

    // a window made to share sees the first one's program, not its vertex array
    glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
    GLFWwindow *shared = glfwCreateWindow(64, 64, "shared", NULL, window);
    check(shared != NULL, "a window can share the first one's objects");
    if (shared)
    {
        SharedDraw job = { shared, prog, { 0 } };
        pthread_t th;

        glfwMakeContextCurrent(shared);
        check(glIsProgram(prog) && !glIsVertexArray(vao), "programs are shared and vertex arrays are not");
        glfwMakeContextCurrent(NULL);

        pthread_create(&th, NULL, drawShared, &job);
        pthread_join(th, NULL);
        check(green(job.px), "it draws with that program from another thread");

        glfwMakeContextCurrent(window);
        glfwDestroyWindow(shared);
    }

    // a window that asks for no profile, the way GLUT-era programs do, gets
    // the old calls
    glfwDefaultWindowHints();
    glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
    GLFWwindow *legacy = glfwCreateWindow(64, 64, "legacy", NULL, NULL);
    check(legacy != NULL, "a window with the default hints makes a context");
    if (legacy)
    {
        GLint mask = 0;
        unsigned char p[4];

        glfwMakeContextCurrent(legacy);
        glGetIntegerv(GL_CONTEXT_PROFILE_MASK, &mask);
        check(mask == GL_CONTEXT_COMPATIBILITY_PROFILE_BIT, "it is a compatibility context");

        glClearColor(1, 0, 0, 1);
        glClear(GL_COLOR_BUFFER_BIT);
        glColor3f(0, 1, 0);
        glBegin(GL_QUADS);
        glVertex2f(-1, -1); glVertex2f(1, -1); glVertex2f(1, 1); glVertex2f(-1, 1);
        glEnd();
        pixel(32, 32, p);
        check(green(p), "glBegin and glEnd draw in it");
        check(glGetError() == GL_NO_ERROR, "no GL errors in it");

        glfwMakeContextCurrent(window);
        glfwDestroyWindow(legacy);
    }

    renderScale(window);

#ifdef MGL_OGL_ES
    // an OpenGL ES window
    glfwDefaultWindowHints();
    glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
    glfwWindowHint(GLFW_CLIENT_API, GLFW_OPENGL_ES_API);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 0);
    GLFWwindow *es = glfwCreateWindow(64, 64, "es", NULL, NULL);
    check(es != NULL, "an OpenGL ES 3.0 request makes a context");
    if (es)
    {
        GLuint vao, prog;
        unsigned char p[4];

        glfwMakeContextCurrent(es);
        check(!strncmp((const char *)glGetString(GL_VERSION), "OpenGL ES 3.1", 13), "and gets ES 3.1");
        check(glfwGetWindowAttrib(es, GLFW_CLIENT_API) == GLFW_OPENGL_ES_API &&
              glfwGetWindowAttrib(es, GLFW_CONTEXT_VERSION_MINOR) == 1, "GLFW agrees it is ES 3.1");

        prog = programOf(es_vs, es_fs);
        glGenVertexArrays(1, &vao);
        glBindVertexArray(vao);
        glUseProgram(prog);
        glClearColor(1, 0, 0, 1);
        glClear(GL_COLOR_BUFFER_BIT);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        pixel(32, 32, p);
        check(green(p), "a GLSL ES 3.00 program draws in it");
        check(glGetError() == GL_NO_ERROR, "no GL errors in it");
        glfwSwapBuffers(es);

        glfwMakeContextCurrent(window);
        glfwDestroyWindow(es);
    }
#endif

    glfwTerminate();
    printf("%s\n", fails ? "FAILED" : "passed");
    return fails ? 1 : 0;
}

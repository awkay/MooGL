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

#include "MGLContext.h"

#include <dlfcn.h>
#include <pthread.h>
#include <stdio.h>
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
            if (!same(got, c) || !same(undrawn, i ? kept : (half ? shownL : shownR)) ||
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
            if (!same(half ? shownR : shownL, c) || !same(half ? shownL : shownR, undrawn))
            {
                printf("  interval %d frame %d: shown %u,%u,%u and %u,%u,%u\n", interval, i,
                       shownL[0], shownL[1], shownL[2], shownR[0], shownR[1], shownR[2]);
                ok = 0;
            }
        }
        check(ok && presented() - before == (GLuint)frames && restores() - copies == (GLuint)frames,
              interval ? "with vsync on, half a frame drawn keeps the other half, and GL_FRONT is the frame shown"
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
            check(ok && same(got, c) && same(undrawn, shownL) && same(fl, c) && same(fr, shownL) &&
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

        check(green(f[0]) && red(f[1]) && green(k[0]) && red(k[1]) &&
              green(bl[0]) && red(bl[1]) && green(cp[0]) && red(cp[1]) && glGetError() == GL_NO_ERROR,
              interval ? "after a vsync swap, GL_FRONT, GL_BACK, a blit and a copy from the window read the frame"
                       : "after a vsync-off swap, GL_FRONT, GL_BACK, a blit and a copy from the window read the frame");
    }
    glfwSwapInterval(1);

    check(glGetError() == GL_NO_ERROR, "no GL errors");

    backBufferFrames();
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

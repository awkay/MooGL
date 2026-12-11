/*
 * test_cgl.c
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
 * Contexts made the old way, through CGL and AGL, before any GL call: what
 * screen savers, visualisers and early ports did. Linked to libmoogl alone,
 * so every CGL, AGL and GL call here lands in MooGL.
 */

#define GL_SILENCE_DEPRECATION
#include <OpenGL/OpenGL.h>
#include <OpenGL/gl.h>
#include <AGL/agl.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "MGLContext.h"

#ifndef GL_CONTEXT_PROFILE_MASK
#define GL_CONTEXT_PROFILE_MASK 0x9126
#define GL_CONTEXT_CORE_PROFILE_BIT 0x00000001
#endif

static int fails;

static void check(int ok, const char *what)
{
    printf("  [%s] %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) fails++;
}

static int near(GLubyte a, int b) { return a + 3 >= b && a <= b + 3; }

static int pixelIs(int x, int y, int r, int g, int b)
{
    GLubyte p[4];

    glReadPixels(x, y, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, p);
    return near(p[0], r) && near(p[1], g) && near(p[2], b);
}

// the default framebuffer, red, with a green quad over its left half
static int drawsWithBeginEnd(void)
{
    GLint vp[4];

    glGetIntegerv(GL_VIEWPORT, vp);
    glClearColor(1, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glColor3f(0, 1, 0);
    glBegin(GL_QUADS);
    glVertex2f(-1, -1); glVertex2f(0, -1); glVertex2f(0, 1); glVertex2f(-1, 1);
    glEnd();

    return pixelIs(vp[2] / 4, vp[3] / 2, 0, 255, 0) && pixelIs(3 * vp[2] / 4, vp[3] / 2, 255, 0, 0) &&
           glGetError() == GL_NO_ERROR;
}

static void cgl(void)
{
    CGLPixelFormatAttribute legacy[] = {
        kCGLPFADoubleBuffer, kCGLPFAAccelerated, kCGLPFADepthSize, (CGLPixelFormatAttribute)24,
        kCGLPFAOpenGLProfile, (CGLPixelFormatAttribute)kCGLOGLPVersion_Legacy, (CGLPixelFormatAttribute)0
    };
    CGLPixelFormatAttribute core[] = {
        kCGLPFAOpenGLProfile, (CGLPixelFormatAttribute)kCGLOGLPVersion_GL4_Core, (CGLPixelFormatAttribute)0
    };
    CGLPixelFormatAttribute stereo[] = { kCGLPFAStereo, (CGLPixelFormatAttribute)0 };
    CGLPixelFormatObj pix = NULL, core_pix = NULL, none = NULL;
    CGLContextObj ctx = NULL, shared = NULL, core_ctx = NULL, mixed = NULL;
    GLint npix = 0, depth = 0, interval = -1;
    GLuint tex = 0;

    printf("CGL\n");

    check(CGLChoosePixelFormat(legacy, &pix, &npix) == kCGLNoError && pix && npix == 1,
          "CGLChoosePixelFormat finds a legacy format");
    CGLDescribePixelFormat(pix, 0, kCGLPFADepthSize, &depth);
    check(depth >= 24, "with the depth buffer it asked for");

    check(CGLCreateContext(pix, NULL, &ctx) == kCGLNoError && ctx, "CGLCreateContext makes a context");
    check(CGLSetCurrentContext(ctx) == kCGLNoError && CGLGetCurrentContext() == ctx, "it can be made current");

    const char *version = (const char *)glGetString(GL_VERSION);
    printf("  %s\n", version ? version : "(none)");
    // Apple's legacy contexts said 2.1, and old programs choose their paths by it
    check(version && strncmp(version, "2.1 ", 4) == 0, "it reports 2.1, as Apple's legacy contexts did");
    check(drawsWithBeginEnd(), "glBegin draws in it and glReadPixels reads it back");
    check(CGLFlushDrawable(ctx) == kCGLNoError, "CGLFlushDrawable");

    GLint zero = 0;
    CGLSetParameter(ctx, kCGLCPSwapInterval, &zero);
    CGLGetParameter(ctx, kCGLCPSwapInterval, &interval);
    check(interval == 0, "kCGLCPSwapInterval is kept");

    check(CGLRetainContext(ctx) == ctx && CGLGetContextRetainCount(ctx) == 2, "contexts are retained");
    CGLReleaseContext(ctx);

    // a context made to share sees the first one's textures
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    check(CGLCreateContext(pix, ctx, &shared) == kCGLNoError && shared, "a context can share with it");
    CGLSetCurrentContext(shared);
    check(glIsTexture(tex) && CGLGetShareGroup(shared) == CGLGetShareGroup(ctx), "and sees its texture");

    check(CGLChoosePixelFormat(core, &core_pix, &npix) == kCGLNoError && core_pix,
          "a GL 4 core format");
    check(CGLCreateContext(core_pix, NULL, &core_ctx) == kCGLNoError, "makes a context");
    CGLSetCurrentContext(core_ctx);
    GLint mask = 0;
    glGetIntegerv(GL_CONTEXT_PROFILE_MASK, &mask);
    version = (const char *)glGetString(GL_VERSION);
    check(version && !strncmp(version, "4.6", 3) && mask == GL_CONTEXT_CORE_PROFILE_BIT, "that is a 4.6 core context");

    check(CGLCreateContext(core_pix, ctx, &mixed) == kCGLBadMatch && mixed == NULL,
          "a core and a legacy context can't share");

    check(CGLChoosePixelFormat(stereo, &none, &npix) == kCGLNoError && none == NULL && npix == 0,
          "a stereo format matches nothing");

    CGLSetCurrentContext(NULL);
    check(CGLGetCurrentContext() == NULL, "no context is current after CGLSetCurrentContext(NULL)");

    CGLDestroyContext(core_ctx);
    CGLDestroyContext(shared);
    CGLDestroyContext(ctx);
    CGLDestroyPixelFormat(core_pix);
    CGLDestroyPixelFormat(pix);
}

// A single-buffered context: glDrawBuffers(1, {GL_BACK}) is allowed and
// writes the left (front) buffer (GL 4.6 17.4.1); GL_DRAW_BUFFER says BACK
static void singleBuffered(void)
{
    CGLPixelFormatAttribute attrs[] = {
        kCGLPFAAccelerated, kCGLPFAOpenGLProfile, (CGLPixelFormatAttribute)kCGLOGLPVersion_Legacy,
        (CGLPixelFormatAttribute)0
    };
    CGLPixelFormatObj pix = NULL;
    CGLContextObj ctx = NULL;
    GLint npix = 0, db = 0;
    GLboolean dbl = GL_TRUE;
    const GLenum back = GL_BACK;
    GLubyte px[4] = { 0 };

    printf("CGL single-buffered\n");
    check(CGLChoosePixelFormat(attrs, &pix, &npix) == kCGLNoError && pix, "a single-buffered format");
    check(CGLCreateContext(pix, NULL, &ctx) == kCGLNoError && ctx, "makes a context");
    CGLSetCurrentContext(ctx);
    glGetBooleanv(GL_DOUBLEBUFFER, &dbl);
    check(dbl == GL_FALSE && glGetError() == GL_NO_ERROR, "GL_DOUBLEBUFFER is false");

    glDrawBuffers(1, &back);
    check(glGetError() == GL_NO_ERROR, "glDrawBuffers(1, {GL_BACK}) is allowed");
    glGetIntegerv(GL_DRAW_BUFFER, &db);
    check(db == GL_BACK, "GL_DRAW_BUFFER reads GL_BACK");
    glClearColor(1, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glReadBuffer(GL_FRONT);
    glReadPixels(1, 1, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
    check(near(px[0], 255) && near(px[1], 0) && glGetError() == GL_NO_ERROR, "and the clear lands in the front buffer");
    glDrawBuffer(GL_BACK);
    check(glGetError() == GL_INVALID_OPERATION, "glDrawBuffer(GL_BACK) is still refused");

    CGLSetCurrentContext(NULL);
    CGLDestroyContext(ctx);
    CGLDestroyPixelFormat(pix);
}

// kCGLPFABackingStore asks for the back buffer to survive a swap
// (CGLTypes.h: "back buffer contents are valid after swap"). With
// MGL_SWAP_UNDEFINED in the environment, a context of such a format keeps it
// anyway, and its pixel format says so; one that did not ask follows the
// variable. Without it, every format keeps the back buffer.
static void backingStore(void)
{
    CGLPixelFormatAttribute keep[] = {
        kCGLPFADoubleBuffer, kCGLPFABackingStore, kCGLPFAOpenGLProfile,
        (CGLPixelFormatAttribute)kCGLOGLPVersion_Legacy, (CGLPixelFormatAttribute)0
    };
    CGLPixelFormatAttribute plain[] = {
        kCGLPFADoubleBuffer, kCGLPFAOpenGLProfile, (CGLPixelFormatAttribute)kCGLOGLPVersion_Legacy,
        (CGLPixelFormatAttribute)0
    };
    const char *was = getenv("MGL_SWAP_UNDEFINED");
    char *saved = was ? strdup(was) : NULL;

    printf("CGL backing store\n");
    for (int env = 0; env < 2; env++)
    {
        if (env)
            setenv("MGL_SWAP_UNDEFINED", "1", 1);
        else
            unsetenv("MGL_SWAP_UNDEFINED");

        for (int asks = 0; asks < 2; asks++)
        {
            CGLPixelFormatObj pix = NULL;
            CGLContextObj ctx = NULL;
            GLint npix = 0, described = -1;
            GLuint undefined = 2;
            char what[160];

            check(CGLChoosePixelFormat(asks ? keep : plain, &pix, &npix) == kCGLNoError && pix, "a format");
            check(CGLCreateContext(pix, NULL, &ctx) == kCGLNoError && ctx, "makes a context");
            CGLSetCurrentContext(ctx);
            MGLget(NULL, MGL_SWAP_UNDEFINED, &undefined);
            CGLDescribePixelFormat(pix, 0, kCGLPFABackingStore, &described);
            snprintf(what, sizeof what, "%s MGL_SWAP_UNDEFINED, a format %s kCGLPFABackingStore %s, and says so",
                     env ? "with" : "without", asks ? "asking for" : "without",
                     env && !asks ? "leaves BACK undefined after a swap" : "keeps BACK across a swap");
            check(undefined == (GLuint)(env && !asks) && described == !(env && !asks), what);
            CGLSetCurrentContext(NULL);
            CGLDestroyContext(ctx);
            CGLDestroyPixelFormat(pix);
        }
    }

    if (saved)
        setenv("MGL_SWAP_UNDEFINED", saved, 1);
    else
        unsetenv("MGL_SWAP_UNDEFINED");
    free(saved);
}

// CGLFlushDrawable into CGLSetOffScreen memory copies the frame the swap
// shows, whatever read and pack state the application has, and leaves that
// state as it was, with no GL error
static void offscreen(void)
{
    CGLPixelFormatAttribute attrs[] = {
        kCGLPFADoubleBuffer, kCGLPFAOpenGLProfile, (CGLPixelFormatAttribute)kCGLOGLPVersion_Legacy,
        (CGLPixelFormatAttribute)0
    };
    enum { W = 16, H = 8 };
    static GLubyte mem[W * H * 4], pattern[64];
    CGLPixelFormatObj pix = NULL;
    CGLContextObj ctx = NULL;
    GLint npix = 0, v = 0, ok = 1;
    GLuint pbo = 0;
    GLubyte back[64];

    printf("CGL offscreen\n");
    CGLChoosePixelFormat(attrs, &pix, &npix);
    check(CGLCreateContext(pix, NULL, &ctx) == kCGLNoError && ctx, "a double-buffered context");
    CGLSetCurrentContext(ctx);
    check(CGLSetOffScreen(ctx, W, H, W * 4, mem) == kCGLNoError, "CGLSetOffScreen");

    glViewport(0, 0, W, H);
    glDrawBuffer(GL_FRONT);
    glClearColor(1, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawBuffer(GL_BACK);
    glClearColor(0, 1, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);

    // state an application may well have at a flush
    memset(pattern, 0x5A, sizeof pattern);
    glGenBuffers(1, &pbo);
    glBindBuffer(GL_PIXEL_PACK_BUFFER, pbo);
    glBufferData(GL_PIXEL_PACK_BUFFER, sizeof pattern, pattern, GL_STATIC_READ);
    glPixelStorei(GL_PACK_ALIGNMENT, 8);
    glPixelStorei(GL_PACK_ROW_LENGTH, 3);
    glPixelStorei(GL_PACK_SKIP_PIXELS, 1);
    glPixelStorei(GL_PACK_SKIP_ROWS, 2);
    glReadBuffer(GL_FRONT);
    while (glGetError() != GL_NO_ERROR)
        ;

    check(CGLFlushDrawable(ctx) == kCGLNoError, "CGLFlushDrawable");
    check(glGetError() == GL_NO_ERROR, "raises no GL error");
    for (int i = 0; i < W * H && ok; i++)
        ok = mem[i * 4 + 1] > 250 && mem[i * 4 + 2] < 5;     // BGRA: green, no red
    check(ok, "the memory holds the back buffer's frame, every pixel");

    glGetIntegerv(GL_PIXEL_PACK_BUFFER_BINDING, &v);
    check(v == (GLint)pbo, "the pack buffer stays bound");
    glGetIntegerv(GL_PACK_ALIGNMENT, &v);
    ok = v == 8;
    glGetIntegerv(GL_PACK_ROW_LENGTH, &v);
    ok = ok && v == 3;
    glGetIntegerv(GL_PACK_SKIP_PIXELS, &v);
    ok = ok && v == 1;
    glGetIntegerv(GL_PACK_SKIP_ROWS, &v);
    ok = ok && v == 2;
    check(ok, "the pack parameters are as they were");
    glGetIntegerv(GL_READ_BUFFER, &v);
    check(v == GL_FRONT, "the read buffer is as it was");
    glGetBufferSubData(GL_PIXEL_PACK_BUFFER, 0, sizeof back, back);
    check(memcmp(back, pattern, sizeof back) == 0, "the pack buffer was not written");

    glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
    glDeleteBuffers(1, &pbo);
    CGLSetCurrentContext(NULL);
    CGLDestroyContext(ctx);
    CGLDestroyPixelFormat(pix);
}

static void agl(void)
{
    const GLint attribs[] = { AGL_RGBA, AGL_DOUBLEBUFFER, AGL_DEPTH_SIZE, 16, AGL_NONE };
    GLint interval = -1, one = 1, major = 0, minor = 0;
    void *cgl_ctx = NULL;

    printf("AGL\n");

    aglGetVersion(&major, &minor);
    check(major == 3, "aglGetVersion says 3.0");

    AGLPixelFormat pix = aglChoosePixelFormat(NULL, 0, attribs);
    check(pix != NULL, "aglChoosePixelFormat finds a format");

    AGLContext ctx = aglCreateContext(pix, NULL);
    check(ctx != NULL, "aglCreateContext makes a context");
    check(aglSetCurrentContext(ctx) && aglGetCurrentContext() == ctx, "it can be made current");
    check(drawsWithBeginEnd(), "glBegin draws in it");
    aglSwapBuffers(ctx);
    check(aglGetError() == AGL_NO_ERROR, "aglSwapBuffers");

    aglSetInteger(ctx, AGL_SWAP_INTERVAL, &one);
    aglGetInteger(ctx, AGL_SWAP_INTERVAL, &interval);
    check(interval == 1, "AGL_SWAP_INTERVAL is kept");

    check(aglGetCGLContext(ctx, &cgl_ctx) && cgl_ctx == CGLGetCurrentContext(), "it is a CGL context underneath");

    check(!aglSetDrawable(ctx, (AGLDrawable)&interval) && aglGetError() == AGL_BAD_DRAWABLE,
          "a QuickDraw drawable is refused, as Carbon is gone");

    aglSetCurrentContext(NULL);
    check(aglDestroyContext(ctx), "aglDestroyContext");
    aglDestroyPixelFormat(pix);
}

int main(void)
{
    cgl();
    singleBuffered();
    backingStore();
    offscreen();
    agl();
    printf("%s\n", fails ? "FAILED" : "passed");
    return fails ? 1 : 0;
}

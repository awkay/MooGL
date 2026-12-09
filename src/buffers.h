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

// what glReadPixels does to the pixels after they are converted (rendering.c)
#define MGL_READ_ALPHA_ONE  1u
#define MGL_READ_CLAMP      2u
#define MGL_READ_SWAP       4u
void mglReadPixelsFixups(void *pixels, GLuint pitch, GLenum format, GLenum type, GLsizei width, GLsizei height,
                         GLuint pixel_size, GLuint fixups);

#endif /* buffers_h */

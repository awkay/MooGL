/*
 * harness.h
 * MGL
 *
 * Headless GL context plus the bits GPU tests need to check rendered pixels.
 */

#ifndef mgl_harness_h
#define mgl_harness_h

#define GL_GLEXT_PROTOTYPES 1
#include "glcorearb.h"

#ifdef __cplusplus
extern "C" {
#endif

// Brings up one headless context for the whole run. 0 means no GPU available.
int  mgl_harness_init(void);
void mgl_harness_shutdown(void);

// Drops objects and returns GL state to defaults between tests.
void mgl_harness_reset(void);

// An offscreen colour (and optionally depth/stencil) target to draw into.
typedef struct {
    GLuint fbo;
    GLuint color;
    GLuint depth_stencil;
    GLsizei width;
    GLsizei height;
} MGLTestTarget;

int  mgl_target_create(MGLTestTarget *t, GLsizei w, GLsizei h,
                       GLenum color_internalformat, int want_depth_stencil);
void mgl_target_destroy(MGLTestTarget *t);
void mgl_target_bind(const MGLTestTarget *t);

// Reads the whole target as RGBA8, bottom-up like glReadPixels. Caller frees.
unsigned char *mgl_read_rgba8(const MGLTestTarget *t);

// x,y are GL coordinates (origin bottom-left).
void mgl_pixel_at(const unsigned char *px, const MGLTestTarget *t,
                  int x, int y, unsigned char out_rgba[4]);

// Compiles and links; returns 0 and fills log on failure.
GLuint mgl_build_program(const char *vs_src, const char *fs_src, char *log, int log_size);
GLuint mgl_build_compute_program(const char *cs_src, char *log, int log_size);

// Drains and returns the first GL error, or GL_NO_ERROR.
GLenum mgl_drain_errors(void);

// A VAO with one vec2 attribute at location 0 covering the viewport as 2 triangles.
GLuint mgl_fullscreen_quad(GLuint *out_vbo);

// The ways a game leaves an encoder open on the command buffer before the
// call that follows: a compute dispatch with no flush, or a draw with its pass
// still open, alone or followed by a clear of the lower-left 2x2 with the
// alpha channel masked, or by glFenceSync
typedef enum {
    MGL_OPEN_COMPUTE,
    MGL_OPEN_DRAW,
    MGL_OPEN_CLEAR,
    MGL_OPEN_FENCE,
    MGL_OPEN_WORK_KINDS
} MGLOpenWork;

extern const char *const mgl_open_work_names[MGL_OPEN_WORK_KINDS];

// Leaves that work open. It first clears the bound draw framebuffer red,
// which the dispatch leaves waiting; a draw paints the viewport green, and the
// clear then makes its lower-left 2x2 blue. Program, vertex array and clear
// state are as they were. Its SSBO of 16 uints, zero until the dispatch
// writes i + 1 to each, is left bound at binding 7.
void mgl_leave_open(MGLOpenWork how);

// What mgl_leave_open left at x,y of the framebuffer, as RGBA8
void mgl_open_work_pixel(MGLOpenWork how, int x, int y, unsigned char rgba[4]);

// NULL when px, w by h RGBA8 bottom row first, holds what mgl_leave_open left
// in the framebuffer for that kind of work; otherwise the first wrong pixel
const char *mgl_open_work_check(MGLOpenWork how, const unsigned char *px, int w, int h);

// Draws prog (vec2 position at location 0) with glDrawArrays, glDrawElements
// and glMultiDrawElementsIndirect into three columns; each must read want and
// no GL error may be raised. Returns the number of failures, explained in why.
int mgl_draw_three_ways(GLuint prog, const unsigned char want[4], char *why, int why_size);

// Commits n command buffers, each with one compute dispatch, that the driver
// is told completed with Metal error code (0: as after a GPU hang; 4: ignored,
// whose fence signals are also left out), and waits for them. Returns how many
// command buffers were committed, or -1 if its kernel did not build.
int mgl_fail_command_buffers(int n, unsigned code);

#ifdef __cplusplus
}
#endif

#endif /* mgl_harness_h */

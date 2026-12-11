/*
 * test_compat.c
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
 * The compatibility profile leftovers MGL keeps for old games: the alpha
 * test, and GL_CLAMP as a wrap mode.
 */

#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

#include "mgl_test.h"
#include "harness.h"
#include "mgl_compat.h"
#include "MGLContext.h"

#ifdef MGL_COMPAT_PROFILE

/* The core headers dropped these, so the test spells them out. */
#define MGL_GL_ALPHA_TEST      0x0BC0
#define MGL_GL_ALPHA_TEST_FUNC 0x0BC1
#define MGL_GL_ALPHA_TEST_REF  0x0BC2
#define MGL_GL_CLAMP           0x2900

extern void glAlphaFunc(GLenum func, GLfloat ref);

static const char *QUAD_VS =
    "#version 460 core\n"
    "layout(location = 0) in vec2 p;\n"
    "void main() { gl_Position = vec4(p, 0.0, 1.0); }\n";

/* Red, with the alpha the test wants to try. */
static const char *ALPHA_FS =
    "#version 460 core\n"
    "uniform float a;\n"
    "out vec4 o;\n"
    "void main() { o = vec4(1.0, 0.0, 0.0, a); }\n";

/* Draws the quad over a blue clear and reports the centre pixel's red.
   Red means the fragment survived, blue means the test discarded it. */
static int drawAndReadRed(GLuint prog, float alpha)
{
    MGLTestTarget target;
    GLuint vbo = 0, vao;
    unsigned char rgba[4] = {0};
    unsigned char *px;

    if (!mgl_target_create(&target, 8, 8, GL_RGBA8, 0))
        return -1;

    mgl_target_bind(&target);
    vao = mgl_fullscreen_quad(&vbo);

    glClearColor(0.0f, 0.0f, 1.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);

    glUseProgram(prog);
    glUniform1f(glGetUniformLocation(prog, "a"), alpha);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glFinish();

    px = mgl_read_rgba8(&target);

    if (px)
        mgl_pixel_at(px, &target, 4, 4, rgba);

    free(px);
    glUseProgram(0);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&target);

    return px ? rgba[0] : -1;
}

/* ---------- the alpha test ---------- */

GPU_TEST(compat, alpha_test_discards_below_the_reference)
{
    char log[2048] = "";
    GLuint prog = mgl_build_program(QUAD_VS, ALPHA_FS, log, sizeof log);

    CHECK_MSG(prog != 0, "program did not build: %s", log);
    if (!prog)
        return;

    glEnable(MGL_GL_ALPHA_TEST);
    glAlphaFunc(GL_GREATER, 0.5f);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    // 0.25 is not greater than 0.5, so the blue clear survives
    CHECK_EQ_INT(drawAndReadRed(prog, 0.25f), 0);

    // 0.75 is, so the red draw lands
    CHECK_EQ_INT(drawAndReadRed(prog, 0.75f), 255);

    glDisable(MGL_GL_ALPHA_TEST);
    glAlphaFunc(GL_ALWAYS, 0.0f);
    glDeleteProgram(prog);
}

GPU_TEST(compat, alpha_test_does_nothing_until_it_is_enabled)
{
    char log[2048] = "";
    GLuint prog = mgl_build_program(QUAD_VS, ALPHA_FS, log, sizeof log);

    CHECK_MSG(prog != 0, "program did not build: %s", log);
    if (!prog)
        return;

    // the same compare that discarded above, with the test switched off
    glAlphaFunc(GL_GREATER, 0.5f);
    CHECK_EQ_INT(drawAndReadRed(prog, 0.25f), 255);

    glAlphaFunc(GL_ALWAYS, 0.0f);
    glDeleteProgram(prog);
}

GPU_TEST(compat, alpha_test_honours_every_compare)
{
    struct { GLenum func; int passes; } cases[] = {
        { GL_NEVER,    0 },
        { GL_LESS,     1 },  // 0.25 <  0.5
        { GL_EQUAL,    0 },
        { GL_LEQUAL,   1 },
        { GL_GREATER,  0 },
        { GL_NOTEQUAL, 1 },
        { GL_GEQUAL,   0 },
        { GL_ALWAYS,   1 },
    };
    char log[2048] = "";
    GLuint prog = mgl_build_program(QUAD_VS, ALPHA_FS, log, sizeof log);

    CHECK_MSG(prog != 0, "program did not build: %s", log);
    if (!prog)
        return;

    glEnable(MGL_GL_ALPHA_TEST);

    for (unsigned i = 0; i < sizeof cases / sizeof *cases; i++)
    {
        glAlphaFunc(cases[i].func, 0.5f);

        int red = drawAndReadRed(prog, 0.25f);

        CHECK_MSG(red == (cases[i].passes ? 255 : 0),
                  "compare 0x%x with alpha 0.25 ref 0.5 read red %d, wanted %d",
                  cases[i].func, red, cases[i].passes ? 255 : 0);
    }

    glDisable(MGL_GL_ALPHA_TEST);
    glAlphaFunc(GL_ALWAYS, 0.0f);
    glDeleteProgram(prog);
}

GPU_TEST(compat, alpha_test_state_reads_back)
{
    GLint func = 0;
    GLfloat ref = -1.0f;

    CHECK_EQ_INT(glIsEnabled(MGL_GL_ALPHA_TEST), GL_FALSE);

    glEnable(MGL_GL_ALPHA_TEST);
    CHECK_EQ_INT(glIsEnabled(MGL_GL_ALPHA_TEST), GL_TRUE);

    glAlphaFunc(GL_GEQUAL, 0.25f);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glGetIntegerv(MGL_GL_ALPHA_TEST_FUNC, &func);
    glGetFloatv(MGL_GL_ALPHA_TEST_REF, &ref);
    CHECK_EQ_UINT((GLenum)func, GL_GEQUAL);
    CHECK_MSG(ref > 0.24f && ref < 0.26f, "reference read back %f", ref);

    // GL clamps the reference into [0, 1] as it stores it
    glAlphaFunc(GL_GEQUAL, 4.0f);
    glGetFloatv(MGL_GL_ALPHA_TEST_REF, &ref);
    CHECK_MSG(ref > 0.99f && ref < 1.01f, "reference 4.0 stored as %f", ref);

    glDisable(MGL_GL_ALPHA_TEST);
    glAlphaFunc(GL_ALWAYS, 0.0f);
    CHECK_EQ_INT(glIsEnabled(MGL_GL_ALPHA_TEST), GL_FALSE);
}

GPU_TEST(compat, alpha_func_rejects_a_compare_it_does_not_know)
{
    mgl_drain_errors();

    glAlphaFunc(GL_TRIANGLES, 0.5f);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_ENUM);
}

// Toggling the alpha test between two draws with one program in one pass must
// change what the second draw keeps. The test picks the fragment function's
// coverage variant (drawNeedsCoverage in MGLRenderer.m), so here the first
// draw of the program is the one that needs it.
GPU_TEST(compat, alpha_test_toggled_between_draws_with_one_program_takes_effect)
{
    char log[2048] = "";
    GLuint prog = mgl_build_program(QUAD_VS, ALPHA_FS, log, sizeof log);
    MGLTestTarget target;
    GLuint vbo = 0, vao;
    unsigned char l[4] = {0}, r[4] = {0};
    unsigned char *px;

    CHECK_MSG(prog != 0, "program did not build: %s", log);
    if (!prog)
        return;
    if (!mgl_target_create(&target, 8, 8, GL_RGBA8, 0))
        SKIP("no target");

    mgl_target_bind(&target);
    vao = mgl_fullscreen_quad(&vbo);
    glClearColor(0.0f, 0.0f, 1.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    glUseProgram(prog);
    glUniform1f(glGetUniformLocation(prog, "a"), 0.25f);
    glAlphaFunc(GL_GREATER, 0.5f);

    glEnable(MGL_GL_ALPHA_TEST);
    glViewport(0, 0, 4, 8);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    glDisable(MGL_GL_ALPHA_TEST);
    glViewport(4, 0, 4, 8);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    px = mgl_read_rgba8(&target);
    if (px)
    {
        mgl_pixel_at(px, &target, 2, 4, l);
        mgl_pixel_at(px, &target, 6, 4, r);
    }
    free(px);

    // the test discarded 0.25 on the left, and was off on the right
    CHECK_MSG(l[0] == 0 && l[2] == 255, "left %d,%d,%d, want blue", l[0], l[1], l[2]);
    CHECK_MSG(r[0] == 255 && r[2] == 0, "right %d,%d,%d, want red", r[0], r[1], r[2]);

    glViewport(0, 0, 8, 8);
    glAlphaFunc(GL_ALWAYS, 0.0f);
    glUseProgram(0);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteProgram(prog);
    mgl_target_destroy(&target);
}

/* ---------- the coverage variant ----------
 *
 * A fragment function holds the alpha test's discard only in its coverage
 * variant; the plain one has none, so Apple's hidden-surface removal can treat
 * it as opaque. Which one a draw uses is pipeline state, keyed by whether the
 * test is on (compatibility profile 17.3.2). A key that misses the test draws
 * with whichever the program used last. */

static GLuint statOf(GLenum which)
{
    GLuint v = 0;

    MGLget(NULL, which, &v);
    return v;
}

/* Draws prog into n columns of a 4n x 4 target over a blue clear, column i
   with the alpha test on when on[i], in one pass, and reports each column's
   red: 255 the fragment survived, 0 the test discarded it. `reuses` gets
   how many draws reused the previous draw's pipeline, per column. */
static bool alphaColumns(GLuint prog, float alpha, int n, const int *on, int *red, GLuint *reuses)
{
    MGLTestTarget target;
    GLuint vbo = 0, vao;
    unsigned char *px;

    if (!mgl_target_create(&target, 4 * n, 4, GL_RGBA8, 0))
        return false;

    mgl_target_bind(&target);
    vao = mgl_fullscreen_quad(&vbo);
    glClearColor(0.0f, 0.0f, 1.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    glUseProgram(prog);
    glUniform1f(glGetUniformLocation(prog, "a"), alpha);
    glAlphaFunc(GL_GREATER, 0.5f);

    for (int i = 0; i < n; i++)
    {
        GLuint before = statOf(MGL_STAT_PIPELINE_REUSES);

        if (on[i])
            glEnable(MGL_GL_ALPHA_TEST);
        else
            glDisable(MGL_GL_ALPHA_TEST);

        glViewport(4 * i, 0, 4, 4);
        glDrawArrays(GL_TRIANGLES, 0, 6);

        if (reuses)
            reuses[i] = statOf(MGL_STAT_PIPELINE_REUSES) - before;
    }

    glDisable(MGL_GL_ALPHA_TEST);
    glAlphaFunc(GL_ALWAYS, 0.0f);
    px = mgl_read_rgba8(&target);

    for (int i = 0; i < n; i++)
    {
        unsigned char c[4] = { 0 };

        if (px)
            mgl_pixel_at(px, &target, 4 * i + 2, 2, c);
        red[i] = px ? c[0] : -1;
    }

    free(px);
    glViewport(0, 0, 8, 8);
    glUseProgram(0);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&target);

    return px != NULL;
}

// The plain function draws first; the test switched on for the next draw of
// the same program in the same pass has to take the variant, and off again
// the plain one. Before the variant existed the test was a uniform; with the
// key missing it, the second draw reused the plain pipeline and kept 0.25.
GPU_TEST(compat, alpha_test_switched_on_after_a_plain_draw_discards)
{
    static const int on[3] = { 0, 1, 0 };
    char log[2048] = "";
    GLuint prog = mgl_build_program(QUAD_VS, ALPHA_FS, log, sizeof log);
    int red[3];

    CHECK_MSG(prog != 0, "program did not build: %s", log);
    if (!prog || !alphaColumns(prog, 0.25f, 3, on, red, NULL))
        return;

    CHECK_MSG(red[0] == 255, "off, first draw: red %d, want 255", red[0]);
    CHECK_MSG(red[1] == 0, "on: red %d, want 0 (0.25 is not greater than 0.5)", red[1]);
    CHECK_MSG(red[2] == 255, "off again: red %d, want 255", red[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glDeleteProgram(prog);
}

// The other order: the program's first draw needs the variant. Drawn with the
// variant after the test is switched off, the pixels would still be right (the
// uniform says "off"), so what this checks there is that the draw does not
// reuse the alpha-tested pipeline, which would keep the discard in every later
// draw and lose the saving. A source of its own: the memo finds both
// pipelines of MSL another test drew already.
GPU_TEST(compat, alpha_test_on_for_a_programs_first_draw_then_off_and_on)
{
    static const int on[3] = { 1, 0, 1 };
    static const char *FS =
        "#version 460 core\n"
        "uniform float a;\n"
        "out vec4 alphaFirst;\n"
        "void main() { alphaFirst = vec4(1.0, 0.0, 0.0, a); }\n";
    char log[2048] = "";
    GLuint prog = mgl_build_program(QUAD_VS, FS, log, sizeof log);
    int red[3];
    GLuint reuses[3];

    CHECK_MSG(prog != 0, "program did not build: %s", log);
    if (!prog || !alphaColumns(prog, 0.25f, 3, on, red, reuses))
        return;

    CHECK_MSG(red[0] == 0, "on, first draw: red %d, want 0", red[0]);
    CHECK_MSG(red[1] == 255, "off: red %d, want 255", red[1]);
    CHECK_MSG(red[2] == 0, "on again: red %d, want 0", red[2]);
    // the first draw with the test off must not reuse the alpha-tested
    // pipeline; switched on again it may find that one in the memo
    CHECK_MSG(reuses[1] == 0, "the draw after the test went off reused the last pipeline");
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glDeleteProgram(prog);
}

// A program that is never drawn with the alpha test (or a sample mask) never
// compiles its variant, so programs that do not need it cost nothing more.
GPU_TEST(compat, a_program_never_alpha_tested_compiles_no_variant)
{
    // a source no other test draws: programs with the same MSL share one
    // Metal function, and with it the variant
    static const char *UNIQUE_FS =
        "#version 460 core\n"
        "uniform float a;\n"
        "out vec4 neverAlphaTestedYet;\n"
        "void main() { neverAlphaTestedYet = vec4(1.0, 0.0, 0.0, a); }\n";
    static const int on[2] = { 0, 0 };
    char log[2048] = "";
    GLuint prog = mgl_build_program(QUAD_VS, UNIQUE_FS, log, sizeof log);
    GLuint before = statOf(MGL_STAT_FN_VARIANT_COMPILES);
    int red[2];

    CHECK_MSG(prog != 0, "program did not build: %s", log);
    if (!prog || !alphaColumns(prog, 0.25f, 2, on, red, NULL))
        return;

    CHECK_MSG(red[0] == 255 && red[1] == 255, "reds %d %d, want 255", red[0], red[1]);
    CHECK_EQ_UINT(statOf(MGL_STAT_FN_VARIANT_COMPILES) - before, 0);

    // and one alpha-tested draw compiles it once, however often it toggles
    static const int toggles[4] = { 1, 0, 1, 0 };
    int red4[4];

    if (alphaColumns(prog, 0.25f, 4, toggles, red4, NULL))
        CHECK_MSG(red4[0] == 0 && red4[1] == 255 && red4[2] == 0 && red4[3] == 255,
                  "reds %d %d %d %d", red4[0], red4[1], red4[2], red4[3]);
    CHECK_MSG(statOf(MGL_STAT_FN_VARIANT_COMPILES) - before == 1, "%u variants compiled",
              statOf(MGL_STAT_FN_VARIANT_COMPILES) - before);
    glDeleteProgram(prog);
}

// The fence is a macro in the MSL (coverageGuards, MGL_COVERAGE_MACRO), so a
// name of the application's that it matched would be replaced there: the
// plain function failed to compile with a uniform or a function named like
// the first macro, MGL_COVERAGE_VARIANT. GLSL reserves names that start with
// gl_ (GLSL 4.60 3.7), and the macro is one now: the old name draws, with the
// alpha test off and on, and a shader declaring the new name is refused.
GPU_TEST(compat, names_like_the_coverage_fence_draw_or_are_refused)
{
    static const char *USES[2] = {
        "#version 460 core\n"
        "uniform float a;\n"
        "uniform float MGL_COVERAGE_VARIANT;\n"
        "out vec4 o;\n"
        "void main() { o = vec4(1.0, MGL_COVERAGE_VARIANT, 0.0, a); }\n",
        "#version 460 core\n"
        "uniform float a;\n"
        "out vec4 o;\n"
        "float MGL_COVERAGE_VARIANT(float x) { return x * 0.5; }\n"
        "void main() { o = vec4(1.0, 0.0, MGL_COVERAGE_VARIANT(0.0), a); }\n",
    };
    static const char *RESERVED[2] = {
        "#version 460 core\n"
        "uniform float gl_MGLCoverageVariant;\n"
        "out vec4 o;\n"
        "void main() { o = vec4(gl_MGLCoverageVariant); }\n",
        "#version 460 core\n"
        "out vec4 o;\n"
        "float gl_MGLCoverageVariant(float x) { return x; }\n"
        "void main() { o = vec4(gl_MGLCoverageVariant(1.0)); }\n",
    };
    static const int on[4] = { 0, 1, 0, 1 };

    for (int i = 0; i < 2; i++)
    {
        char log[2048] = "";
        GLuint prog = mgl_build_program(QUAD_VS, USES[i], log, sizeof log);
        int red[4] = { -1, -1, -1, -1 };

        CHECK_MSG(prog != 0, "shader %d did not build: %s", i, log);
        if (prog && alphaColumns(prog, 0.75f, 4, on, red, NULL))
            CHECK_MSG(red[0] == 255 && red[1] == 255 && red[2] == 255 && red[3] == 255,
                      "shader %d: reds %d %d %d %d", i, red[0], red[1], red[2], red[3]);
        glDeleteProgram(prog);
    }

    for (int i = 0; i < 2; i++)
    {
        GLuint fs = glCreateShader(GL_FRAGMENT_SHADER);
        GLint ok = GL_TRUE;

        glShaderSource(fs, 1, &RESERVED[i], NULL);
        glCompileShader(fs);
        glGetShaderiv(fs, GL_COMPILE_STATUS, &ok);
        CHECK_MSG(ok == GL_FALSE, "reserved shader %d compiled", i);
        glDeleteShader(fs);
    }
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
}

const char *mglProgramFragmentMSL(GLuint program);

// True when nothing outside the fence can change coverage: no sample-mask
// output outside "#if gl_MGLCoverageVariant", and the alpha test's branch
// only as "if (gl_MGLCoverageVariant && ...)". *fenced counts the fenced
// pieces found, so a check that found nothing to look at says so.
static bool plainIsPlain(const char *msl, int *fenced, char *why, size_t n)
{
    int depth = 0, fence_at = -1;

    *fenced = 0;
    for (const char *l = msl; l && *l; l = strchr(l, '\n'), l = l ? l + 1 : NULL)
    {
        const char *e = strchr(l, '\n');
        size_t len = e ? (size_t)(e - l) : strlen(l);
        char line[512];

        snprintf(line, sizeof line, "%.*s", (int)(len < sizeof line - 1 ? len : sizeof line - 1), l);

        const char *t = line;

        while (*t == ' ' || *t == '\t')
            t++;

        if (!strncmp(t, "#if", 3))
        {
            if (!strcmp(t, "#if gl_MGLCoverageVariant") && fence_at < 0)
            {
                fence_at = depth;
                (*fenced)++;
            }
            depth++;
            continue;
        }
        if (!strncmp(t, "#endif", 6))
        {
            depth--;
            if (depth == fence_at)
                fence_at = -1;
            continue;
        }
        if (strstr(line, "mglAlphaTestFunc != 0"))
        {
            if (!strstr(line, "if (gl_MGLCoverageVariant && mglAlphaTestFunc != 0)"))
            {
                snprintf(why, n, "unfenced alpha test: %s", t);
                return false;
            }
            (*fenced)++;
        }
        if (fence_at < 0 && strstr(line, "[[sample_mask]]"))
        {
            snprintf(why, n, "unfenced sample mask: %s", t);
            return false;
        }
    }
    return true;
}

// The function every draw without the alpha test or a sample mask uses is
// opaque to hidden-surface removal only if it holds neither the sample-mask
// output nor the alpha test's discard: both are behind the fence in the MSL,
// and found there (a stage with nothing fenced would pass the first check).
GPU_TEST(compat, the_plain_fragment_function_holds_no_coverage_change)
{
    char log[2048] = "", why[640] = "";
    GLuint prog = mgl_build_program(QUAD_VS, ALPHA_FS, log, sizeof log);
    int fenced = 0;

    CHECK_MSG(prog != 0, "program did not build: %s", log);
    if (!prog)
        return;

    const char *msl = mglProgramFragmentMSL(prog);

    CHECK_MSG(msl != NULL, "no MSL for the fragment stage");
    if (msl)
    {
        CHECK_MSG(plainIsPlain(msl, &fenced, why, sizeof why), "%s", why);
        CHECK_MSG(strstr(msl, "#if gl_MGLCoverageVariant\n") != NULL, "the sample mask is not fenced");
        CHECK_MSG(strstr(msl, "if (gl_MGLCoverageVariant && mglAlphaTestFunc != 0)") != NULL,
                  "the alpha test is not fenced");
        CHECK_MSG(fenced >= 2, "%d fenced pieces", fenced);
    }
    glDeleteProgram(prog);
}

static int variant_errors;

static void variantDebug(GLenum source, GLenum type, GLuint id, GLenum severity,
                         GLsizei length, const GLchar *message, const void *user)
{
    (void)id; (void)severity; (void)length; (void)message; (void)user;
    if (source == GL_DEBUG_SOURCE_SHADER_COMPILER && type == GL_DEBUG_TYPE_ERROR)
        variant_errors++;
}

// A coverage variant that does not compile is tried once, reported once to
// debug output, and its draws are skipped: drawn with the plain function
// they would keep every fragment the alpha test discards. The draws with the
// test off still draw, and two draws with it on in a row are both skipped
// (the second found the plain pipeline still bound). (The switch makes the
// compile fail; a real failure takes the same path.)
GPU_TEST(compat, an_alpha_tested_draw_whose_variant_fails_is_skipped_and_reported_once)
{
    static const char *FS =
        "#version 460 core\n"
        "uniform float a;\n"
        "out vec4 variantFails;\n"
        "void main() { variantFails = vec4(1.0, 0.0, 0.0, a); }\n";
    static const int on[6] = { 1, 0, 1, 1, 0, 1 };
    char log[2048] = "";
    GLuint prog = mgl_build_program(QUAD_VS, FS, log, sizeof log);
    GLuint before = statOf(MGL_STAT_FN_VARIANT_COMPILES);
    int red[6] = { -1, -1, -1, -1, -1, -1 };

    CHECK_MSG(prog != 0, "program did not build: %s", log);
    if (!prog)
        return;

    glEnable(GL_DEBUG_OUTPUT);
    variant_errors = 0;
    glDebugMessageCallback(variantDebug, NULL);
    MGLset(NULL, MGL_TEST_FAIL_FN_VARIANTS, 1);

    // three quarters alpha passes GREATER 0.5: only a skipped draw leaves blue
    bool drew = alphaColumns(prog, 0.75f, 6, on, red, NULL);

    MGLset(NULL, MGL_TEST_FAIL_FN_VARIANTS, 0);
    glDebugMessageCallback(NULL, NULL);
    glDisable(GL_DEBUG_OUTPUT);

    CHECK(drew);
    CHECK_MSG(red[0] == 0 && red[1] == 255 && red[2] == 0 && red[3] == 0 && red[4] == 255 && red[5] == 0,
              "reds %d %d %d %d %d %d", red[0], red[1], red[2], red[3], red[4], red[5]);
    CHECK_EQ_UINT(statOf(MGL_STAT_FN_VARIANT_COMPILES) - before, 1);
    CHECK_EQ_INT(variant_errors, 1);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glDeleteProgram(prog);
}

// A variant can fail on a lookup another state change asked for while the
// pipeline memo's entry still holds a coverage pipeline from before that
// change: the next draw, still needing the variant, must be left out too, not
// handed that older pipeline by the alpha test's swap (swapCoverage). Here the
// change is sample shading, which needs fs_sample_rate's variant. (The
// switch makes the compile fail; a real failure takes the same path.)
GPU_TEST(compat, a_variant_failing_after_a_state_change_leaves_the_next_draw_out_too)
{
    static const char *FS =
        "#version 460 core\n"
        "uniform float a;\n"
        "uniform vec3 c;\n"
        "out vec4 failAfterChange;\n"
        "void main() { failAfterChange = vec4(c, a); }\n";
    char log[2048] = "";
    GLuint prog = mgl_build_program(QUAD_VS, FS, log, sizeof log);
    GLuint fbo, rb, vbo, vao;
    MGLTestTarget t;

    CHECK_MSG(prog != 0, "program did not build: %s", log);
    if (!prog)
        return;

    glGenFramebuffers(1, &fbo);
    glGenRenderbuffers(1, &rb);
    glBindRenderbuffer(GL_RENDERBUFFER, rb);
    glRenderbufferStorageMultisample(GL_RENDERBUFFER, 4, GL_RGBA8, 12, 4);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, rb);
    CHECK_EQ_UINT(glCheckFramebufferStatus(GL_FRAMEBUFFER), GL_FRAMEBUFFER_COMPLETE);
    vao = mgl_fullscreen_quad(&vbo);
    glViewport(0, 0, 12, 4);
    glClearColor(0, 0, 1, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glUseProgram(prog);
    glUniform1f(glGetUniformLocation(prog, "a"), 0.75f);
    glAlphaFunc(GL_GREATER, 0.5f);

    GLint c = glGetUniformLocation(prog, "c");

    // red, with the plain function's variant
    glEnable(MGL_GL_ALPHA_TEST);
    glUniform3f(c, 1, 0, 0);
    glViewport(0, 0, 4, 4);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    // per sample: fs_sample_rate's variant fails, so green is left out, and
    // yellow, with nothing changed since, is left out too
    MGLset(NULL, MGL_TEST_FAIL_FN_VARIANTS, 1);
    glEnable(GL_SAMPLE_SHADING);
    glMinSampleShading(1.0f);
    glUniform3f(c, 0, 1, 0);
    glViewport(4, 0, 4, 4);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glUniform3f(c, 1, 1, 0);
    glViewport(8, 0, 4, 4);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    MGLset(NULL, MGL_TEST_FAIL_FN_VARIANTS, 0);
    glDisable(GL_SAMPLE_SHADING);
    glDisable(MGL_GL_ALPHA_TEST);

    if (mgl_target_create(&t, 12, 4, GL_RGBA8, 0))
    {
        unsigned char px[4];
        unsigned char *all;

        glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo);
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, t.fbo);
        glBlitFramebuffer(0, 0, 12, 4, 0, 0, 12, 4, GL_COLOR_BUFFER_BIT, GL_NEAREST);
        all = mgl_read_rgba8(&t);
        CHECK(all != NULL);
        for (int i = 0; all && i < 3; i++)
        {
            static const unsigned char want[3][3] = { { 255, 0, 0 }, { 0, 0, 255 }, { 0, 0, 255 } };

            mgl_pixel_at(all, &t, 4 * i + 2, 2, px);
            CHECK_MSG(px[0] == want[i][0] && px[1] == want[i][1] && px[2] == want[i][2],
                      "draw %d: %d,%d,%d, want %d,%d,%d", i, px[0], px[1], px[2], want[i][0], want[i][1], want[i][2]);
        }
        free(all);
        mgl_target_destroy(&t);
    }
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo);
    glDeleteRenderbuffers(1, &rb);
    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
}

// A variant that fails is the draw's own failure only for the draw that asked;
// the draws after it with no state change must decide again, or they run the
// pipeline the failed lookup left bound. Here a texture parameter (a LOD bias,
// which needs the texture-parameter wrapper) asks for the new variant, with
// the alpha test on (the wrapper and coverage together) and off (the wrapper
// alone): both the draw that changed it and the next are left out.
GPU_TEST(compat, a_variant_failing_after_a_texture_parameter_change_leaves_the_next_draw_out_too)
{
    static const char *FS =
        "#version 460 core\n"
        "uniform sampler2D t;\n"
        "uniform vec3 c;\n"
        "out vec4 failAfterTexParam;\n"
        "void main() { failAfterTexParam = vec4(c, 0.75 * texture(t, vec2(0.5)).a); }\n";
    static const unsigned char white[4] = { 255, 255, 255, 255 };

    for (int cov = 1; cov >= 0; cov--)
    {
        char log[2048] = "";
        GLuint prog = mgl_build_program(QUAD_VS, FS, log, sizeof log);
        GLuint vbo, vao, tex;
        MGLTestTarget t;

        CHECK_MSG(prog != 0, "program did not build: %s", log);
        if (!prog || !mgl_target_create(&t, 12, 4, GL_RGBA8, 0))
            return;

        glGenTextures(1, &tex);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, tex);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, white);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        mgl_target_bind(&t);
        vao = mgl_fullscreen_quad(&vbo);
        glClearColor(0, 0, 1, 1);
        glClear(GL_COLOR_BUFFER_BIT);
        glUseProgram(prog);
        glUniform1i(glGetUniformLocation(prog, "t"), 0);
        glAlphaFunc(GL_GREATER, 0.5f);
        if (cov)
            glEnable(MGL_GL_ALPHA_TEST);

        GLint c = glGetUniformLocation(prog, "c");

        // red, without the wrapper
        glUniform3f(c, 1, 0, 0);
        glViewport(0, 0, 4, 4);
        glDrawArrays(GL_TRIANGLES, 0, 6);

        // a LOD bias: the variant with the wrapper fails, so green is left
        // out, then the same draw again with no GL call between (nothing
        // dirty), and yellow, with only a uniform and the viewport changed
        // since: all left out
        MGLset(NULL, MGL_TEST_FAIL_FN_VARIANTS, 1);
        glTexParameterf(GL_TEXTURE_2D, GL_TEXTURE_LOD_BIAS, 1.0f);
        glUniform3f(c, 0, 1, 0);
        glViewport(4, 0, 4, 4);
        glDrawArrays(GL_TRIANGLES, 0, 6);
        glDrawArrays(GL_TRIANGLES, 0, 6);
        glUniform3f(c, 1, 1, 0);
        glViewport(8, 0, 4, 4);
        glDrawArrays(GL_TRIANGLES, 0, 6);
        MGLset(NULL, MGL_TEST_FAIL_FN_VARIANTS, 0);
        glDisable(MGL_GL_ALPHA_TEST);
        glFinish();

        unsigned char *all = mgl_read_rgba8(&t);

        CHECK(all != NULL);
        for (int i = 0; all && i < 3; i++)
        {
            static const unsigned char want[3][3] = { { 255, 0, 0 }, { 0, 0, 255 }, { 0, 0, 255 } };
            unsigned char px[4];

            mgl_pixel_at(all, &t, 4 * i + 2, 2, px);
            CHECK_MSG(px[0] == want[i][0] && px[1] == want[i][1] && px[2] == want[i][2],
                      "alpha test %s, draw %d: %d,%d,%d, want %d,%d,%d", cov ? "on" : "off", i,
                      px[0], px[1], px[2], want[i][0], want[i][1], want[i][2]);
        }
        free(all);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

        glUseProgram(0);
        glDeleteProgram(prog);
        glDeleteTextures(1, &tex);
        glDeleteVertexArrays(1, &vao);
        glDeleteBuffers(1, &vbo);
        mgl_target_destroy(&t);
    }
}

// One fragment stage that takes all three macros a fragment function can be
// asked for: page checks (a storage image on an empty unit), the
// texture-parameter wrapper (a LOD bias) and coverage (the alpha test). Each
// of the eight combinations must draw with all three as they are, whichever
// came before it and in whichever order the state was changed: one in a
// selection (pipeline key) and one outside it (swapCoverage) change together
// here. Per draw, left half alpha 0.25 (discarded with the alpha test on, so
// black), right half alpha 0.75 (drawn): red, green from the texture (level 1,
// 255, only with the bias honoured; level 0 is 0), blue from the image (the
// store read back, 255; on the empty unit the checked function drops it and
// reads 0, the plain one reads its stand-in back).
GPU_TEST(compat, the_alpha_test_texture_wrapper_and_page_checks_compose_in_every_order)
{
    static const char *FS =
        "#version 460 core\n"
        "uniform sampler2D t;\n"
        "layout(rgba8, binding = 1) uniform image2D img;\n"
        "out vec4 threeMacros;\n"
        "void main() {\n"
        "    float g = texture(t, gl_FragCoord.xy / vec2(16.0, 8.0)).g;\n"
        "    imageStore(img, ivec2(0), vec4(1.0));\n"
        "    float b = imageLoad(img, ivec2(0)).r;\n"
        "    threeMacros = vec4(1.0, g, b, gl_FragCoord.x < 8.0 ? 0.25 : 0.75);\n"
        "}\n";
    // Gray code both ways (one change a step), then counting both ways (up
    // to all three at once); bit 0 the alpha test, 1 the bias, 2 the empty unit
    static const int seq[32] = { 0, 1, 3, 2, 6, 7, 5, 4,   4, 5, 7, 6, 2, 3, 1, 0,
                                 0, 1, 2, 3, 4, 5, 6, 7,   7, 6, 5, 4, 3, 2, 1, 0 };
    char log[2048] = "";
    GLuint prog = mgl_build_program(QUAD_VS, FS, log, sizeof log);
    GLuint vbo, vao, tex, img;
    MGLTestTarget t;
    unsigned char level0[16 * 8 * 4], level1[8 * 4 * 4];

    CHECK_MSG(prog != 0, "program did not build: %s", log);
    if (!prog || !mgl_target_create(&t, 16, 8, GL_RGBA8, 0))
        return;

    for (int i = 0; i < 16 * 8; i++)
        memcpy(level0 + 4 * i, (unsigned char[4]){ 0, 0, 0, 255 }, 4);
    for (int i = 0; i < 8 * 4; i++)
        memcpy(level1 + 4 * i, (unsigned char[4]){ 0, 255, 0, 255 }, 4);
    glGenTextures(1, &tex);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 16, 8, 0, GL_RGBA, GL_UNSIGNED_BYTE, level0);
    glTexImage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 8, 4, 0, GL_RGBA, GL_UNSIGNED_BYTE, level1);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 1);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST_MIPMAP_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glGenTextures(1, &img);
    glBindTexture(GL_TEXTURE_2D, img);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 4, 4);
    glBindTexture(GL_TEXTURE_2D, tex);

    mgl_target_bind(&t);
    vao = mgl_fullscreen_quad(&vbo);
    glClearColor(0, 0, 0, 1);
    glUseProgram(prog);
    glUniform1i(glGetUniformLocation(prog, "t"), 0);
    glAlphaFunc(GL_GREATER, 0.5f);

    for (int k = 0; k < 32; k++)
    {
        int s = seq[k], cov = s & 1, bias = (s >> 1) & 1, empty = (s >> 2) & 1;

        // the alpha test first on the way up, last on the way down
        for (int step = 0; step < 3; step++)
            switch ((k & 8) ? 2 - step : step)
            {
            case 0:
                if (cov)
                    glEnable(MGL_GL_ALPHA_TEST);
                else
                    glDisable(MGL_GL_ALPHA_TEST);
                break;
            case 1:
                glTexParameterf(GL_TEXTURE_2D, GL_TEXTURE_LOD_BIAS, bias ? 1.0f : 0.0f);
                break;
            case 2:
                glBindImageTexture(1, empty ? 0 : img, 0, GL_FALSE, 0, GL_READ_WRITE, GL_RGBA8);
                break;
            }
        glClear(GL_COLOR_BUFFER_BIT);
        glDrawArrays(GL_TRIANGLES, 0, 6);
        glFinish();

        unsigned char *all = mgl_read_rgba8(&t);
        unsigned char l[4] = { 0 }, r[4] = { 0 };
        unsigned char want[3] = { 255, bias ? 255 : 0, empty ? 0 : 255 };

        CHECK(all != NULL);
        if (!all)
            break;
        mgl_pixel_at(all, &t, 4, 4, l);
        mgl_pixel_at(all, &t, 12, 4, r);
        free(all);
        CHECK_MSG(r[0] == want[0] && r[1] == want[1] && r[2] == want[2],
                  "step %d (alpha test %d, bias %d, empty unit %d): drawn half %d,%d,%d, want %d,%d,%d",
                  k, cov, bias, empty, r[0], r[1], r[2], want[0], want[1], want[2]);
        CHECK_MSG(cov ? (l[0] == 0 && l[1] == 0 && l[2] == 0) : (l[0] == r[0] && l[1] == r[1] && l[2] == r[2]),
                  "step %d (alpha test %d, bias %d, empty unit %d): alpha 0.25 half %d,%d,%d",
                  k, cov, bias, empty, l[0], l[1], l[2]);
    }

    glDisable(MGL_GL_ALPHA_TEST);
    glBindImageTexture(1, 0, 0, GL_FALSE, 0, GL_READ_WRITE, GL_RGBA8);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteTextures(1, &tex);
    glDeleteTextures(1, &img);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// Pipelines with the plain function and with its coverage variant differ only
// in that: the alpha test switched on together with blending has to end in
// the blended variant, not the unblended pipeline's other function. A guard:
// swapCoverage refuses with DIRTY_STATE, but the full path that DIRTY_STATE
// sends the draw down would correct a swap anyway, so removing that refusal
// does not fail this; removing the full path's run would.
GPU_TEST(compat, alpha_test_and_blending_switched_on_together_blend)
{
    char log[2048] = "";
    GLuint prog = mgl_build_program(QUAD_VS, ALPHA_FS, log, sizeof log);
    MGLTestTarget target;
    GLuint vbo = 0, vao;
    unsigned char *px, c[4] = { 0 };

    CHECK_MSG(prog != 0, "program did not build: %s", log);
    if (!prog || !mgl_target_create(&target, 16, 4, GL_RGBA8, 0))
        return;

    mgl_target_bind(&target);
    vao = mgl_fullscreen_quad(&vbo);
    glClearColor(0.0f, 0.0f, 1.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    glUseProgram(prog);
    glUniform1f(glGetUniformLocation(prog, "a"), 1.0f);
    glAlphaFunc(GL_GREATER, 0.5f);

    // off, on, off: both pipelines built, in one memo entry
    for (int i = 0; i < 3; i++)
    {
        if (i == 1)
            glEnable(MGL_GL_ALPHA_TEST);
        else
            glDisable(MGL_GL_ALPHA_TEST);
        glViewport(4 * i, 0, 4, 4);
        glDrawArrays(GL_TRIANGLES, 0, 6);
    }

    // on again, blending red onto the blue clear
    glEnable(GL_BLEND);
    glBlendFunc(GL_ONE, GL_ONE);
    glEnable(MGL_GL_ALPHA_TEST);
    glViewport(12, 0, 4, 4);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    glDisable(GL_BLEND);
    glDisable(MGL_GL_ALPHA_TEST);
    glAlphaFunc(GL_ALWAYS, 0.0f);
    px = mgl_read_rgba8(&target);
    if (px)
        mgl_pixel_at(px, &target, 14, 2, c);
    CHECK_MSG(px && c[0] > 250 && c[2] > 250, "the blended draw is %d,%d,%d, want red over blue", c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    free(px);
    glViewport(0, 0, 8, 8);
    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&target);
}

// A program pipeline draws through the merged program MGL links from its
// stages (pipeline_draw.c); its fragment stage has the same two variants.
GPU_TEST(compat, alpha_test_switched_on_between_draws_of_a_program_pipeline)
{
    static const char *SEP_VS =
        "#version 450 core\n"
        "layout(location = 0) in vec2 p;\n"
        "out gl_PerVertex { vec4 gl_Position; };\n"
        "void main() { gl_Position = vec4(p, 0.0, 1.0); }\n";
    MGLTestTarget target;
    GLuint vp, fp, pipe, vbo = 0, vao;
    unsigned char c[3][4];
    unsigned char *px;

    if (!mgl_target_create(&target, 12, 4, GL_RGBA8, 0))
        SKIP("no target");

    vp = glCreateShaderProgramv(GL_VERTEX_SHADER, 1, &SEP_VS);
    fp = glCreateShaderProgramv(GL_FRAGMENT_SHADER, 1, &ALPHA_FS);
    glGenProgramPipelines(1, &pipe);
    glUseProgramStages(pipe, GL_VERTEX_SHADER_BIT, vp);
    glUseProgramStages(pipe, GL_FRAGMENT_SHADER_BIT, fp);
    glBindProgramPipeline(pipe);
    glProgramUniform1f(fp, glGetUniformLocation(fp, "a"), 0.25f);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    mgl_target_bind(&target);
    vao = mgl_fullscreen_quad(&vbo);
    glClearColor(0.0f, 0.0f, 1.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    glAlphaFunc(GL_GREATER, 0.5f);

    for (int i = 0; i < 3; i++)
    {
        if (i == 1)
            glEnable(MGL_GL_ALPHA_TEST);
        else
            glDisable(MGL_GL_ALPHA_TEST);
        glViewport(4 * i, 0, 4, 4);
        glDrawArrays(GL_TRIANGLES, 0, 6);
    }

    glDisable(MGL_GL_ALPHA_TEST);
    glAlphaFunc(GL_ALWAYS, 0.0f);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    px = mgl_read_rgba8(&target);
    for (int i = 0; px && i < 3; i++)
        mgl_pixel_at(px, &target, 4 * i + 2, 2, c[i]);
    free(px);

    if (px)
    {
        CHECK_MSG(c[0][0] == 255, "off: red %d, want 255", c[0][0]);
        CHECK_MSG(c[1][0] == 0 && c[1][2] == 255, "on: %d,%d,%d, want blue", c[1][0], c[1][1], c[1][2]);
        CHECK_MSG(c[2][0] == 255, "off again: red %d, want 255", c[2][0]);
    }

    glViewport(0, 0, 8, 8);
    glBindProgramPipeline(0);
    glDeleteProgramPipelines(1, &pipe);
    glDeleteProgram(vp);
    glDeleteProgram(fp);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&target);
}

// A program writing gl_CullDistance draws through a twin with a generated
// geometry stage (cull_distance.c), built from what was linked; its fragment
// stage takes the variant the same way, through the geometry path's pipeline.
GPU_TEST(compat, alpha_test_switched_on_between_draws_of_a_culling_program)
{
    static const char *CULL_VS =
        "#version 450\n"
        "layout(location = 0) in vec2 p;\n"
        "out float gl_CullDistance[1];\n"
        "void main() { gl_Position = vec4(p, 0.0, 1.0); gl_CullDistance[0] = 1.0; }\n";
    static const int on[3] = { 0, 1, 0 };
    char log[2048] = "";
    GLuint prog = mgl_build_program(CULL_VS, ALPHA_FS, log, sizeof log);
    int red[3];

    CHECK_MSG(prog != 0, "program did not build: %s", log);
    if (!prog || !alphaColumns(prog, 0.25f, 3, on, red, NULL))
        return;

    CHECK_MSG(red[0] == 255, "off: red %d, want 255", red[0]);
    CHECK_MSG(red[1] == 0, "on: red %d, want 0", red[1]);
    CHECK_MSG(red[2] == 255, "off again: red %d, want 255", red[2]);

    // and the program's first draw needing it
    static const int first[2] = { 1, 0 };
    GLuint prog2 = mgl_build_program(CULL_VS, ALPHA_FS, log, sizeof log);

    if (prog2 && alphaColumns(prog2, 0.25f, 2, first, red, NULL))
        CHECK_MSG(red[0] == 0 && red[1] == 255, "first draw on: reds %d %d, want 0 255", red[0], red[1]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glDeleteProgram(prog);
    glDeleteProgram(prog2);
}

/* ---------- GL_CLAMP, the wrap mode that came before the two ---------- */

GPU_TEST(compat, legacy_clamp_is_stored_as_clamp_to_border)
{
    GLuint tex = 0, samp = 0;
    GLint got = 0;

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);

    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, MGL_GL_CLAMP);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, MGL_GL_CLAMP);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glGetTexParameteriv(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, &got);
    CHECK_EQ_UINT((GLenum)got, GL_CLAMP_TO_BORDER);

    got = 0;
    glGetTexParameteriv(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, &got);
    CHECK_EQ_UINT((GLenum)got, GL_CLAMP_TO_BORDER);

    glGenSamplers(1, &samp);
    glSamplerParameteri(samp, GL_TEXTURE_WRAP_S, MGL_GL_CLAMP);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    got = 0;
    glGetSamplerParameteriv(samp, GL_TEXTURE_WRAP_S, &got);
    CHECK_EQ_UINT((GLenum)got, GL_CLAMP_TO_BORDER);

    glDeleteSamplers(1, &samp);
    glDeleteTextures(1, &tex);
}

GPU_TEST(compat, legacy_clamp_samples_the_border_colour)
{
    static const char *fs =
        "#version 460 core\n"
        "uniform sampler2D s;\n"
        "out vec4 o;\n"
        // well outside [0, 1], so the wrap mode decides what comes back
        "void main() { o = texture(s, vec2(3.0, 3.0)); }\n";
    char log[2048] = "";
    GLuint prog = mgl_build_program(QUAD_VS, fs, log, sizeof log);
    GLuint tex = 0, vbo = 0, vao;
    // Metal keeps three border colours, so the test asks for one of them
    GLfloat border[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
    unsigned char red[4] = { 255, 0, 0, 255 };
    unsigned char rgba[4] = {0};
    unsigned char *px;
    MGLTestTarget target;

    CHECK_MSG(prog != 0, "program did not build: %s", log);
    if (!prog)
        return;

    CHECK(mgl_target_create(&target, 8, 8, GL_RGBA8, 0));
    mgl_target_bind(&target);
    vao = mgl_fullscreen_quad(&vbo);

    // after the target, whose own colour texture lands on a unit as it is made
    glActiveTexture(GL_TEXTURE0);
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, red);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, MGL_GL_CLAMP);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, MGL_GL_CLAMP);
    glTexParameterfv(GL_TEXTURE_2D, GL_TEXTURE_BORDER_COLOR, border);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);

    glUseProgram(prog);
    glUniform1i(glGetUniformLocation(prog, "s"), 0);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glFinish();
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    px = mgl_read_rgba8(&target);

    if (px)
        mgl_pixel_at(px, &target, 4, 4, rgba);

    // the white border, not the red texel
    CHECK_MSG(rgba[0] > 200 && rgba[1] > 200 && rgba[2] > 200,
              "sampled outside the texture and read %u,%u,%u,%u", rgba[0], rgba[1], rgba[2], rgba[3]);

    free(px);
    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteTextures(1, &tex);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&target);
}

#endif /* MGL_COMPAT_PROFILE */

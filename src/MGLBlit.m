/*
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
 * MGLBlit.m
 * MGL
 *
 * Metal blit operations for texture-to-texture and framebuffer-to-texture
 * copies. Provides the two mtl_funcs entries that were declared in
 * glm_context.h but never assigned in MGLRenderer.m:
 *   mtlCopyTexSubImage   — read framebuffer → texture
 *   mtlCopyImageSubData  — texture → texture (glCopyImageSubData)
 */

#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include "glm_context.h"
#include "mgl_format_table.h"
#include "mgl_log.h"

// Private MGLRenderer methods reachable through mtl_funcs.mtlObj.
@interface NSObject (MGLBlitInternal)
- (id<MTLBlitCommandEncoder>) newBlitEncoder;
- (id<MTLBlitCommandEncoder>) newBlitEncoderLeavingClears;
- (bool) pendingClearTouches: (Texture *) tex;
- (id<MTLTexture>) readSourceTexture:(GLMContext)glm_ctx forFormat:(GLenum)format;
- (NSUInteger) readPlane;
- (void) applyPendingClears;
- (bool) bindMTLTexture:(Texture *)tex;
- (void) flushCommandBuffer: (bool) finish;
- (void) settleAtomicsOf: (Texture *) tex;
- (bool) shaderBlitFrom: (id<MTLTexture>) src origin: (MTLOrigin) srcOrigin size: (MTLSize) srcSize
                     to: (id<MTLTexture>) dst origin: (MTLOrigin) dstOrigin size: (MTLSize) dstSize;
- (bool) fillMultisample: (id<MTLTexture>) dst from: (id<MTLTexture>) src
                      sx: (NSUInteger) sx sy: (NSUInteger) sy
                      dx: (NSUInteger) dx dy: (NSUInteger) dy
                       w: (NSUInteger) w h: (NSUInteger) h
                   depth: (bool) do_depth stencil: (bool) do_stencil;
@end

void mtlCopyTexSubImage(GLMContext glm_ctx, Texture *tex, GLint level,
    GLint xoffset, GLint yoffset, GLint slice, GLint x, GLint y,
    GLsizei width, GLsizei height)
{
    @autoreleasepool {
        if (!tex || width <= 0 || height <= 0) return;

        id renderer = (__bridge id)glm_ctx->mtl_funcs.mtlObj;

        if (![renderer bindMTLTexture:tex] || !tex->mtl_data) return;

        // a depth or stencil destination reads the framebuffer's depth and
        // stencil, not its colour read buffer
        const MGLFormatDesc *fd = mglFormatDesc(tex->internalformat);
        GLenum from = fd->kind == MGL_FMT_DEPTH_STENCIL ? GL_DEPTH_STENCIL
                    : fd->kind == MGL_FMT_DEPTH ? GL_DEPTH_COMPONENT
                    : fd->kind == MGL_FMT_STENCIL ? GL_STENCIL_INDEX : GL_RGBA;

        id<MTLTexture> srcTex = [renderer readSourceTexture:glm_ctx forFormat:from];
        if (!srcTex) return;

        id<MTLTexture> dstTex = (__bridge id<MTLTexture>)(tex->mtl_data);

        // the clears are applied once, so every encoder below leaves them
        [renderer applyPendingClears];

        // depth in another format -- 16 bits from a 24 bit buffer, say -- is
        // drawn across, which converts it; a copy cannot
        if (from != GL_RGBA && srcTex.pixelFormat != dstTex.pixelFormat && level == 0 && slice == 0 &&
            dstTex.textureType == MTLTextureType2D)
        {
            [renderer fillMultisample:dstTex from:srcTex sx:(NSUInteger)x sy:(NSUInteger)y
                                   dx:(NSUInteger)xoffset dy:(NSUInteger)yoffset
                                    w:(NSUInteger)width h:(NSUInteger)height
                                depth:(from != GL_STENCIL_INDEX) stencil:(from != GL_DEPTH_COMPONENT)];
            return;
        }

        // A blit copies bytes. Colour in another format -- the BGRA window into
        // an RGBA texture, RGBA into RG -- is drawn across instead, and so is
        // anything whose channels move: alpha lives in R for GL_ALPHA and in G
        // for GL_LUMINANCE_ALPHA, and an RGB format kept in RGBA reads alpha 1.
        int legacy = mglLegacyFormatClass(tex->internalformat);
        bool rgb_in_rgba = (fd->base_format == GL_RGB || fd->base_format == GL_RGB_INTEGER) && legacy < 2;
        bool converts = fd->kind == MGL_FMT_COLOR_FLOAT || fd->kind == MGL_FMT_COLOR_INT ||
                        fd->kind == MGL_FMT_COLOR_UINT;

        if (from == GL_RGBA && converts &&
            (srcTex.pixelFormat != dstTex.pixelFormat || legacy == 2 || legacy == 4 || rgb_in_rgba) &&
            srcTex.sampleCount == 1 && dstTex.textureType != MTLTextureType3D && dstTex.sampleCount == 1)
        {
            // a slice of a 3D texture goes through a 2D one first
            if (srcTex.textureType != MTLTextureType2D || [renderer readPlane] != 0)
            {
                MTLTextureDescriptor *d =
                    [MTLTextureDescriptor texture2DDescriptorWithPixelFormat: srcTex.pixelFormat
                                                                       width: (NSUInteger)width
                                                                      height: (NSUInteger)height
                                                                   mipmapped: NO];
                d.usage = MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;
                d.storageMode = MTLStorageModePrivate;

                id<MTLTexture> flat = [srcTex.device newTextureWithDescriptor: d];
                id<MTLBlitCommandEncoder> copy = [renderer newBlitEncoderLeavingClears];

                [copy copyFromTexture: srcTex sourceSlice: 0 sourceLevel: 0
                         sourceOrigin: MTLOriginMake((NSUInteger)x, (NSUInteger)y, [renderer readPlane])
                           sourceSize: MTLSizeMake((NSUInteger)width, (NSUInteger)height, 1)
                            toTexture: flat destinationSlice: 0 destinationLevel: 0
                    destinationOrigin: MTLOriginMake(0, 0, 0)];
                [copy endEncoding];

                srcTex = flat;
                x = y = 0;
            }

            id<MTLTexture> view = srcTex;
            id<MTLTexture> target = dstTex;

            if (legacy == 2 || legacy == 4 || rgb_in_rgba)
            {
                MTLTextureSwizzleChannels sw =
                    legacy == 2 ? MTLTextureSwizzleChannelsMake(MTLTextureSwizzleAlpha, MTLTextureSwizzleAlpha,
                                                                MTLTextureSwizzleAlpha, MTLTextureSwizzleAlpha) :
                    legacy == 4 ? MTLTextureSwizzleChannelsMake(MTLTextureSwizzleRed, MTLTextureSwizzleAlpha,
                                                                MTLTextureSwizzleRed, MTLTextureSwizzleAlpha) :
                                  MTLTextureSwizzleChannelsMake(MTLTextureSwizzleRed, MTLTextureSwizzleGreen,
                                                                MTLTextureSwizzleBlue, MTLTextureSwizzleOne);

                view = [srcTex newTextureViewWithPixelFormat:srcTex.pixelFormat textureType:MTLTextureType2D
                                                      levels:NSMakeRange(0, 1) slices:NSMakeRange(0, 1)
                                                     swizzle:sw];
            }

            if (level != 0 || slice != 0 || dstTex.textureType != MTLTextureType2D)
                target = [dstTex newTextureViewWithPixelFormat:dstTex.pixelFormat textureType:MTLTextureType2D
                                                        levels:NSMakeRange((NSUInteger)level, 1)
                                                        slices:NSMakeRange((NSUInteger)slice, 1)];

            [renderer shaderBlitFrom:view origin:MTLOriginMake((NSUInteger)x, (NSUInteger)y, 0)
                                size:MTLSizeMake((NSUInteger)width, (NSUInteger)height, 1)
                                  to:target origin:MTLOriginMake((NSUInteger)xoffset, (NSUInteger)yoffset, 0)
                                size:MTLSizeMake((NSUInteger)width, (NSUInteger)height, 1)];
            return;
        }

        id<MTLBlitCommandEncoder> blit = [renderer newBlitEncoderLeavingClears];

        // GL counts rows from the bottom, Metal from the top.  User FBOs are
        // already rasterised flipped (renderTargetIsFlipped) so their Metal
        // pixels are in GL order and need no adjustment.  The default
        // framebuffer is Metal-native and must be flipped.
        bool srcFlipped = true;
        NSUInteger srcY = srcFlipped
            ? (NSUInteger)y
            : srcTex.height - (NSUInteger)y - (NSUInteger)height;

        [blit copyFromTexture:srcTex
                 sourceSlice:0
                 sourceLevel:0
                sourceOrigin:MTLOriginMake((NSUInteger)x, srcY, [renderer readPlane])
                  sourceSize:MTLSizeMake((NSUInteger)width, (NSUInteger)height, 1)
                   toTexture:dstTex
          destinationSlice:(dstTex.textureType == MTLTextureType3D ? 0 : (NSUInteger)slice)
          destinationLevel:(NSUInteger)level
         destinationOrigin:MTLOriginMake((NSUInteger)xoffset, (NSUInteger)yoffset,
                                         dstTex.textureType == MTLTextureType3D ? (NSUInteger)slice : 0)];

        [blit endEncoding];
    }
}

// How a format's region is measured: one block covers block_w by block_h
// texels and takes bytes_per_block bytes.
static void blockShape(GLenum internalformat, GLuint *bw, GLuint *bh, GLuint *bytes)
{
    const MGLFormatDesc *d = mglFormatDesc(internalformat);

    *bw = (d && d->block_w) ? d->block_w : 1;
    *bh = (d && d->block_h) ? d->block_h : 1;
    *bytes = (d && d->bytes_per_block) ? d->bytes_per_block : 4;
}

static NSUInteger roundUp16(NSUInteger v)
{
    return (v + 15) & ~(NSUInteger)15;
}

// GL lets glCopyImageSubData copy between two different internal formats as
// long as they are the same size class; Metal's texture to texture blit wants
// one pixel format. So the bytes go out to a buffer and come back in, which is
// format blind. Only the mismatched case pays for it.
static void copyThroughBuffer(id<MTLBlitCommandEncoder> blit,
    id<MTLTexture> srcMetal, Texture *srcTex, GLint srcLevel, GLint srcX, GLint srcY,
    id<MTLTexture> dstMetal, Texture *dstTex, GLint dstLevel, GLint dstX, GLint dstY,
    GLsizei width, GLsizei height,
    NSUInteger layers, NSUInteger copyDepth,
    bool srcIs3D, bool dstIs3D, GLint srcZ, GLint dstZ)
{
    GLuint sbw, sbh, sbytes, dbw, dbh, dbytes;
    NSUInteger blocksX, blocksY, bpr, bpi, stride, dstW, dstH;
    id<MTLBuffer> staging;

    blockShape(srcTex->internalformat, &sbw, &sbh, &sbytes);
    blockShape(dstTex->internalformat, &dbw, &dbh, &dbytes);

    // the region is given in the source's texels; what travels is whole blocks
    blocksX = ((NSUInteger)width  + sbw - 1) / sbw;
    blocksY = ((NSUInteger)height + sbh - 1) / sbh;

    // and the same blocks land as that many of the destination's own texels
    dstW = blocksX * dbw;
    dstH = blocksY * dbh;

    if (dstX + (NSUInteger)dstW > (NSUInteger)dstMetal.width)
        dstW = (NSUInteger)dstMetal.width - (NSUInteger)dstX;
    if (dstY + (NSUInteger)dstH > (NSUInteger)dstMetal.height)
        dstH = (NSUInteger)dstMetal.height - (NSUInteger)dstY;

    bpr = blocksX * sbytes;
    bpi = bpr * blocksY;

    if (bpr == 0 || bpi == 0 || dstW == 0 || dstH == 0)
        return;

    stride = (copyDepth > 1) ? bpi : roundUp16(bpi);
    staging = [srcMetal.device newBufferWithLength:stride * layers * copyDepth
                                           options:MTLResourceStorageModePrivate];

    if (staging == nil)
        return;

    for (NSUInteger i = 0; i < layers; i++)
    {
        NSUInteger srcSlice   = srcIs3D ? 0 : (NSUInteger)srcZ + i;
        NSUInteger dstSlice   = dstIs3D ? 0 : (NSUInteger)dstZ + i;
        NSUInteger srcZOrigin = srcIs3D ? (NSUInteger)srcZ + i : 0;
        NSUInteger dstZOrigin = dstIs3D ? (NSUInteger)dstZ + i : 0;
        NSUInteger at = i * stride;

        [blit copyFromTexture:srcMetal
                  sourceSlice:srcSlice
                  sourceLevel:(NSUInteger)srcLevel
                 sourceOrigin:MTLOriginMake((NSUInteger)srcX, (NSUInteger)srcY, srcZOrigin)
                   sourceSize:MTLSizeMake((NSUInteger)width, (NSUInteger)height, copyDepth)
                     toBuffer:staging
            destinationOffset:at
       destinationBytesPerRow:bpr
     destinationBytesPerImage:bpi];

        [blit copyFromBuffer:staging
                sourceOffset:at
           sourceBytesPerRow:bpr
         sourceBytesPerImage:bpi
                  sourceSize:MTLSizeMake(dstW, dstH, copyDepth)
                   toTexture:dstMetal
            destinationSlice:dstSlice
            destinationLevel:(NSUInteger)dstLevel
           destinationOrigin:MTLOriginMake((NSUInteger)dstX, (NSUInteger)dstY, dstZOrigin)];
    }
}

static bool regionInMetalLevel(id<MTLTexture> t, GLint level, GLint x, GLint y, GLint z,
                               GLsizei w, GLsizei h, GLsizei d)
{
    NSUInteger l = (NSUInteger)level;
    bool is3d = t.textureType == MTLTextureType3D;
    bool rows_are_layers = t.textureType == MTLTextureType1DArray;
    NSUInteger layers = t.textureType == MTLTextureTypeCube || t.textureType == MTLTextureTypeCubeArray ?
                        t.arrayLength * 6 : t.arrayLength;

    if (l >= t.mipmapLevelCount || (NSUInteger)(x + w) > MAX(t.width >> l, 1))
        return false;

    if (rows_are_layers)
        return (NSUInteger)(y + h) <= t.arrayLength && d == 1 && z == 0;

    if ((NSUInteger)(y + h) > MAX(t.height >> l, 1))
        return false;

    return is3d ? (NSUInteger)(z + d) <= MAX(t.depth >> l, 1) : (NSUInteger)(z + d) <= layers;
}

// Where a row of one image of a CPU-only level starts, in whole blocks (a
// texel is a block one wide and one high): the level's face of a cube map, a
// layer of an array, or a slice of a 3D level. NULL where it is not there.
typedef struct { GLuint bw, bh, unit; } CopyUnits;

static CopyUnits copyUnits(const Texture *tex, const TextureLevel *lvl)
{
    const MGLFormatDesc *desc = mglFormatDesc(tex->internalformat);

    if (mglFormatIsCompressed(tex->internalformat) && desc && desc->block_w)
        return (CopyUnits){ desc->block_w, desc->block_h, desc->bytes_per_block };
    return (CopyUnits){ 1, 1, lvl->width ? (GLuint)(lvl->pitch / lvl->width) : 0 };
}

static uint8_t *cpuImageRow(Texture *tex, GLint level, GLint layer, GLint x, GLint y, CopyUnits u, size_t *pitch)
{
    bool cube = tex->target == GL_TEXTURE_CUBE_MAP;
    TextureLevel *lvl;
    size_t rows, image;

    if (layer < 0 || (cube && layer >= 6) || tex->target == GL_TEXTURE_1D_ARRAY)
        return NULL;

    lvl = tex->faces[cube ? layer : 0].levels ? &tex->faces[cube ? layer : 0].levels[level] : NULL;
    if (lvl == NULL || lvl->data == 0 || lvl->pitch == 0 || u.unit == 0)
        return NULL;

    rows = ((lvl->height ? lvl->height : 1) + u.bh - 1) / u.bh;
    image = cube ? 0 : (size_t)layer * lvl->pitch * rows;
    *pitch = lvl->pitch;

    if (image + ((size_t)y / u.bh + 1) * lvl->pitch > lvl->data_size)
        return NULL;

    return (uint8_t *)lvl->data + image + ((size_t)y / u.bh) * lvl->pitch + ((size_t)x / u.bw) * u.unit;
}

static bool isDepthOrStencil(MTLPixelFormat f)
{
    switch (f)
    {
        case MTLPixelFormatDepth16Unorm: case MTLPixelFormatDepth32Float: case MTLPixelFormatStencil8:
        case MTLPixelFormatDepth32Float_Stencil8: case MTLPixelFormatX32_Stencil8:
            return true;
        default:
            return false;
    }
}

// glCopyImageSubData where one side, or both, is a level only the CPU copy
// holds. Between two such levels it is a copy of memory; from one into a
// texture the bytes are staged and blitted, after the work already queued;
// from a texture into one they are blitted out and waited for. Depth and
// stencil are held differently by the CPU copy and Metal, so only the copy
// of memory takes them.
static void copyWithCPULevel(id renderer, Texture *srcTex, GLint srcLevel, GLint srcX, GLint srcY, GLint srcZ,
                             Texture *dstTex, GLint dstLevel, GLint dstX, GLint dstY, GLint dstZ,
                             GLsizei width, GLsizei height, GLsizei depth, bool srcCPU, bool dstCPU)
{
    id<MTLTexture> srcMetal = (__bridge id<MTLTexture>)(srcTex->mtl_data);
    id<MTLTexture> dstMetal = (__bridge id<MTLTexture>)(dstTex->mtl_data);
    const TextureLevel *sl = &srcTex->faces[srcTex->target == GL_TEXTURE_CUBE_MAP ? srcZ : 0].levels[srcLevel];
    const TextureLevel *dl = &dstTex->faces[dstTex->target == GL_TEXTURE_CUBE_MAP ? dstZ : 0].levels[dstLevel];
    CopyUnits su = copyUnits(srcTex, sl), du = copyUnits(dstTex, dl);
    size_t urow = (size_t)((width + su.bw - 1) / su.bw) * su.unit;
    size_t rows = (size_t)((height + su.bh - 1) / su.bh);

    if (su.bw != du.bw || su.bh != du.bh || su.unit != du.unit || su.unit == 0 ||
        (!(srcCPU && dstCPU) && (isDepthOrStencil(srcMetal.pixelFormat) || isDepthOrStencil(dstMetal.pixelFormat))))
    {
        MGL_ERR("MGL: glCopyImageSubData: level %d of texture %u or level %d of texture %u is kept only in its CPU "
                "copy, and this pair of formats cannot be copied to or from it; nothing copied\n",
                srcLevel, srcTex->name, dstLevel, dstTex->name);
        return;
    }

    for (GLsizei i = 0; i < depth; i++)
    {
        size_t sp = 0, dp = 0;
        uint8_t *s = srcCPU ? cpuImageRow(srcTex, srcLevel, srcZ + i, srcX, srcY, su, &sp) : NULL;
        uint8_t *d = dstCPU ? cpuImageRow(dstTex, dstLevel, dstZ + i, dstX, dstY, du, &dp) : NULL;

        if ((srcCPU && s == NULL) || (dstCPU && d == NULL))
        {
            MGL_ERR("MGL: glCopyImageSubData: no CPU copy of layer %d of level %d; nothing copied\n",
                    srcCPU ? srcZ + i : dstZ + i, srcCPU ? srcLevel : dstLevel);
            return;
        }

        if (srcCPU && dstCPU)
        {
            for (size_t r = 0; r < rows; r++)
                memmove(d + r * dp, s + r * sp, urow);
            continue;
        }

        size_t staged_pitch = (urow + 255) & ~(size_t)255;
        id<MTLBlitCommandEncoder> blit = [renderer pendingClearTouches: srcTex] || [renderer pendingClearTouches: dstTex]
                                       ? [renderer newBlitEncoder] : [renderer newBlitEncoderLeavingClears];
        id<MTLDevice> device = srcCPU ? dstMetal.device : srcMetal.device;
        id<MTLBuffer> staging = [device newBufferWithLength: staged_pitch * rows options: MTLResourceStorageModeShared];

        // applying a clear first can make either texture again
        srcMetal = (__bridge id<MTLTexture>)(srcTex->mtl_data);
        dstMetal = (__bridge id<MTLTexture>)(dstTex->mtl_data);

        if (blit == nil || staging == nil || (srcCPU ? dstMetal : srcMetal) == nil)
        {
            [blit endEncoding];
            return;
        }

        if (srcCPU)
        {
            bool is3d = dstTex->target == GL_TEXTURE_3D;

            for (size_t r = 0; r < rows; r++)
                memcpy((uint8_t *)staging.contents + r * staged_pitch, s + r * sp, urow);

            [blit copyFromBuffer: staging sourceOffset: 0 sourceBytesPerRow: staged_pitch
                 sourceBytesPerImage: staged_pitch * rows sourceSize: MTLSizeMake((NSUInteger)width, (NSUInteger)height, 1)
                           toTexture: dstMetal destinationSlice: is3d ? 0 : (NSUInteger)(dstZ + i)
                    destinationLevel: (NSUInteger)dstLevel
                   destinationOrigin: MTLOriginMake((NSUInteger)dstX, (NSUInteger)dstY, is3d ? (NSUInteger)(dstZ + i) : 0)];
            [blit endEncoding];
        }
        else
        {
            bool is3d = srcTex->target == GL_TEXTURE_3D;

            [blit copyFromTexture: srcMetal sourceSlice: is3d ? 0 : (NSUInteger)(srcZ + i)
                      sourceLevel: (NSUInteger)srcLevel
                     sourceOrigin: MTLOriginMake((NSUInteger)srcX, (NSUInteger)srcY, is3d ? (NSUInteger)(srcZ + i) : 0)
                       sourceSize: MTLSizeMake((NSUInteger)width, (NSUInteger)height, 1)
                         toBuffer: staging destinationOffset: 0 destinationBytesPerRow: staged_pitch
           destinationBytesPerImage: staged_pitch * rows];
            [blit endEncoding];
            [renderer flushCommandBuffer: true];

            for (size_t r = 0; r < rows; r++)
                memcpy(d + r * dp, (uint8_t *)staging.contents + r * staged_pitch, urow);
        }
    }
}

void mtlCopyImageSubData(GLMContext glm_ctx,
    Texture *srcTex, GLint srcLevel, GLint srcX, GLint srcY, GLint srcZ,
    Texture *dstTex, GLint dstLevel, GLint dstX, GLint dstY, GLint dstZ,
    GLsizei width, GLsizei height, GLsizei depth)
{
    @autoreleasepool {
        if (!srcTex || !dstTex || width <= 0 || height <= 0 || depth <= 0) return;

        id renderer = (__bridge id)glm_ctx->mtl_funcs.mtlObj;

        if (![renderer bindMTLTexture:srcTex] || !srcTex->mtl_data) return;
        if (![renderer bindMTLTexture:dstTex] || !dstTex->mtl_data) return;

        // a blit out of a texture image atomics wrote waits for them
        [renderer settleAtomicsOf:srcTex];

        id<MTLTexture> srcMetal = (__bridge id<MTLTexture>)(srcTex->mtl_data);
        id<MTLTexture> dstMetal = (__bridge id<MTLTexture>)(dstTex->mtl_data);

        // A level of a size its mip chain does not have, or past its end, is
        // legal in a mutable texture and lives only in the CPU copy
        bool srcCPU = srcTex->faces[0].levels && mglLevelCPUOnly(srcTex, srcLevel);
        bool dstCPU = dstTex->faces[0].levels && mglLevelCPUOnly(dstTex, dstLevel);

        if (srcCPU || dstCPU)
        {
            copyWithCPULevel(renderer, srcTex, srcLevel, srcX, srcY, srcZ, dstTex, dstLevel, dstX, dstY, dstZ,
                             width, height, depth, srcCPU, dstCPU);
            return;
        }

        // Anything else is checked against what Metal holds as well as the GL
        // level, so no copy runs past the end of a Metal level.
        if (!regionInMetalLevel(srcMetal, srcLevel, srcX, srcY, srcZ, width, height, depth) ||
            !regionInMetalLevel(dstMetal, dstLevel, dstX, dstY, dstZ, width, height, depth))
        {
            MGL_ERR("MGL: glCopyImageSubData: level %d of texture %u or level %d of texture %u is not the size "
                    "its mip chain has; nothing copied\n", srcLevel, srcTex->name, dstLevel, dstTex->name);
            return;
        }

        // a clear still waiting for either image lands before the copy
        id<MTLBlitCommandEncoder> blit = [renderer pendingClearTouches: srcTex] || [renderer pendingClearTouches: dstTex]
                                       ? [renderer newBlitEncoder] : [renderer newBlitEncoderLeavingClears];

        // applying a clear first can make either texture again
        srcMetal = (__bridge id<MTLTexture>)(srcTex->mtl_data);
        dstMetal = (__bridge id<MTLTexture>)(dstTex->mtl_data);
        if (blit == nil || srcMetal == nil || dstMetal == nil)
        {
            [blit endEncoding];
            return;
        }

        // Metal's copyFromTexture: treats the slice parameter differently for
        // 3D textures (ignored; depth is in origin.z / size.depth) vs. array
        // and cube textures (slice selects the layer / face).
        bool srcIs3D = (srcTex->target == GL_TEXTURE_3D);
        bool dstIs3D = (dstTex->target == GL_TEXTURE_3D);

        // sourceSize.depth only moves multiple images for a 3D texture. An array
        // or cube face needs one call per layer, or only the first one is copied.
        NSUInteger layers = (srcIs3D && dstIs3D) ? 1 : (NSUInteger)depth;
        NSUInteger copyDepth = (srcIs3D && dstIs3D) ? (NSUInteger)depth : 1;

        if (srcMetal.pixelFormat != dstMetal.pixelFormat)
        {
            copyThroughBuffer(blit, srcMetal, srcTex, srcLevel, srcX, srcY,
                              dstMetal, dstTex, dstLevel, dstX, dstY,
                              width, height, layers, copyDepth,
                              srcIs3D, dstIs3D, srcZ, dstZ);
            [blit endEncoding];
            return;
        }

        for (NSUInteger i = 0; i < layers; i++)
        {
            NSUInteger srcSlice   = srcIs3D ? 0 : (NSUInteger)srcZ + i;
            NSUInteger dstSlice   = dstIs3D ? 0 : (NSUInteger)dstZ + i;
            NSUInteger srcZOrigin = srcIs3D ? (NSUInteger)srcZ + i : 0;
            NSUInteger dstZOrigin = dstIs3D ? (NSUInteger)dstZ + i : 0;

            [blit copyFromTexture:srcMetal
                     sourceSlice:srcSlice
                     sourceLevel:(NSUInteger)srcLevel
                    sourceOrigin:MTLOriginMake((NSUInteger)srcX, (NSUInteger)srcY, srcZOrigin)
                      sourceSize:MTLSizeMake((NSUInteger)width, (NSUInteger)height, copyDepth)
                       toTexture:dstMetal
              destinationSlice:dstSlice
              destinationLevel:(NSUInteger)dstLevel
             destinationOrigin:MTLOriginMake((NSUInteger)dstX, (NSUInteger)dstY, dstZOrigin)];
        }

        [blit endEncoding];
    }
}

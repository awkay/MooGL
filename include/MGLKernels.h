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
 * MGLKernels.h
 * MGL
 */

#ifndef MGLKernels_h
#define MGLKernels_h

#include <stdint.h>
#include <stdbool.h>

// Shared struct: must match the MSL MGLVtxAdj byte for byte.
// MSL bool is 1 byte; the enum MTLIndexType is uint8_t.
typedef struct {
    uint8_t idxType;            // 0 = UInt16, 1 = UInt32
    bool    isTriFan;
    bool    isPrimRestart;
    bool    isUint8Index;
    bool    isProvokingVertexLast;
} MGLVtxAdj;

// Query result flags — same values as the MSL MGLQueryResultFlagBits.
enum {
    MGL_QUERY_RESULT_64_BIT                = 0x00000001,
    MGL_QUERY_RESULT_WAIT_BIT              = 0x00000002,
    MGL_QUERY_RESULT_WITH_AVAILABILITY_BIT = 0x00000004,
    MGL_QUERY_RESULT_PARTIAL_BIT           = 0x00000008,
};

#ifdef __OBJC__

#import <Metal/Metal.h>

@interface MGLKernelLibrary : NSObject

- (instancetype) initWithDevice: (id<MTLDevice>) device;

- (id<MTLComputePipelineState>) pipelineNamed: (const char *) name;

- (bool) encodeConvertUint8Indices: (id<MTLComputeCommandEncoder>) enc
                            source: (id<MTLBuffer>) src
                      sourceOffset: (NSUInteger) srcOffset
                       destination: (id<MTLBuffer>) dst
                             count: (NSUInteger) count
                           keepFF: (bool) mapSentinel;

- (bool) encodeSamplesToLayers: (id<MTLComputeCommandEncoder>) enc
                          from: (id<MTLTexture>) src
                    firstLayer: (NSUInteger) first
                            to: (id<MTLTexture>) dst
                        layers: (NSUInteger) layers
                          kind: (int) kind;

- (bool) encodeSample0: (id<MTLComputeCommandEncoder>) enc
                  from: (id<MTLTexture>) src
                    to: (id<MTLTexture>) dst
              unsigned: (bool) is_unsigned;

- (bool) encodeWidenUint16Indices: (id<MTLComputeCommandEncoder>) enc
                           source: (id<MTLBuffer>) src
                     sourceOffset: (NSUInteger) srcOffset
                      destination: (id<MTLBuffer>) dst
                            count: (NSUInteger) count;

// one depth level, width x height x layers floats (16-bit unorm values with
// unorm16), from src (a one-level 2D array view of the level above,
// srcWidth x srcHeight)
- (bool) encodeDownsampleDepth: (id<MTLComputeCommandEncoder>) enc
                          from: (id<MTLTexture>) src
                         width: (NSUInteger) srcWidth
                        height: (NSUInteger) srcHeight
                            to: (id<MTLBuffer>) dst
                         width: (NSUInteger) width
                        height: (NSUInteger) height
                        layers: (NSUInteger) layers
                       unorm16: (bool) unorm16;

- (bool) encodeRemapRestartIndex: (id<MTLComputeCommandEncoder>) enc
                          buffer: (id<MTLBuffer>) buf
                          offset: (NSUInteger) offset
                           count: (NSUInteger) count
                       indexType: (MTLIndexType) type
                    restartIndex: (uint32_t) glIndex;

- (bool) encodeFillBuffer: (id<MTLComputeCommandEncoder>) enc
                   buffer: (id<MTLBuffer>) buf
                   offset: (NSUInteger) offset
                wordCount: (NSUInteger) words
                    value: (uint32_t) v;

- (bool) encodeCopyBufferBytes: (id<MTLComputeCommandEncoder>) enc
                        source: (id<MTLBuffer>) src
                   sourceOffset: (NSUInteger) so
                   destination: (id<MTLBuffer>) dst
              destinationOffset: (NSUInteger) doff
                           size: (NSUInteger) size;

// dst gets one stride-sized record per slot, in slot-list order
- (bool) encodeGatherVertices: (id<MTLComputeCommandEncoder>) enc
                       source: (id<MTLBuffer>) src
                  destination: (id<MTLBuffer>) dst
            destinationOffset: (NSUInteger) doff
                        slots: (id<MTLBuffer>) slots
                        count: (NSUInteger) count
                       stride: (NSUInteger) stride;

- (bool) encodeTriFanIndexes: (id<MTLComputeCommandEncoder>) enc
                  fanIndices: (id<MTLBuffer>) fan
                      offset: (NSUInteger) fanOffset
                       count: (NSUInteger) fanCount
                  triIndices: (id<MTLBuffer>) tri
                   indexType: (MTLIndexType) type
                      vtxAdj: (MGLVtxAdj) adj;

@end

#endif // __OBJC__

#endif /* MGLKernels_h */

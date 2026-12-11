// Tiny textured draws in raw Metal: N draws of 48x31-pixel tiles of a 1920x1200
// RGBA8 target with a Depth32Float attachment, four 256x256 textures, the state set once, one command buffer
// a frame. Prints the median GPU time of the frames.
#import <Metal/Metal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }
int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc < 6) { fprintf(stderr, "tiny_draw_probe <shader.metal> <draws> <bind30 0|1> <layout 0 stacked|1 spread|2 full-screen> <depth 0 none|1 less|2 lequal> [frames]\n"); return 2; }
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> q = [dev newCommandQueue];
    NSError *err = nil;
    NSString *src = [NSString stringWithContentsOfFile:@(argv[1]) encoding:NSUTF8StringEncoding error:&err];
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
    if (!lib) { printf("%s\n", err.description.UTF8String); return 1; }
    int N = atoi(argv[2]), bind30 = atoi(argv[3]); uint32_t spread = (uint32_t)atoi(argv[4]); int dmode = atoi(argv[5]); int frames = argc > 6 ? atoi(argv[6]) : 200, warm = 30;
    MTLTextureDescriptor *cd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:1920 height:1200 mipmapped:NO];
    cd.usage = MTLTextureUsageRenderTarget; cd.storageMode = MTLStorageModePrivate;
    id<MTLTexture> col = [dev newTextureWithDescriptor:cd];
    MTLTextureDescriptor *dd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float width:1920 height:1200 mipmapped:NO];
    dd.usage = MTLTextureUsageRenderTarget; dd.storageMode = MTLStorageModePrivate;
    id<MTLTexture> dep = [dev newTextureWithDescriptor:dd];
    MTLDepthStencilDescriptor *dsd = [MTLDepthStencilDescriptor new];
    dsd.depthCompareFunction = dmode == 1 ? MTLCompareFunctionLess : MTLCompareFunctionLessEqual; dsd.depthWriteEnabled = YES;
    id<MTLDepthStencilState> dss = [dev newDepthStencilStateWithDescriptor:dsd];
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:256 height:256 mipmapped:NO];
    td.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> tex[4];
    uint32_t *px = malloc(256 * 256 * 4);
    for (int i = 0; i < 256 * 256; i++) px[i] = 0xff808080u;
    for (int k = 0; k < 4; k++) { tex[k] = [dev newTextureWithDescriptor:td]; [tex[k] replaceRegion:MTLRegionMake2D(0, 0, 256, 256) mipmapLevel:0 withBytes:px bytesPerRow:1024]; }
    MTLSamplerDescriptor *sd = [MTLSamplerDescriptor new];
    sd.minFilter = sd.magFilter = MTLSamplerMinMagFilterLinear;
    id<MTLSamplerState> smp = [dev newSamplerStateWithDescriptor:sd];
    MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
    pd.vertexFunction = [lib newFunctionWithName:@"tinyvs"];
    pd.fragmentFunction = [lib newFunctionWithName:@"mgl_fragment_main"];
    pd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    if (dmode) pd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    id<MTLRenderPipelineState> ps = [dev newRenderPipelineStateWithDescriptor:pd error:&err];
    if (!ps) { printf("pipeline: %s\n", err.description.UTF8String); return 1; }
    int afunc = 0; float aref = 0; uint32_t mask = 0xffffffffu; uint32_t texp[4 * 8] = { 0 };
    double *t = malloc(sizeof(double) * frames);
    for (int f = -warm; f < frames; f++) {
      id<MTLCommandBuffer> cb = [q commandBuffer];
      MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
      rp.colorAttachments[0].texture = col; rp.colorAttachments[0].loadAction = MTLLoadActionClear;
      rp.colorAttachments[0].storeAction = MTLStoreActionStore;
      if (dmode) { rp.depthAttachment.texture = dep; rp.depthAttachment.loadAction = MTLLoadActionClear; rp.depthAttachment.clearDepth = 1.0; rp.depthAttachment.storeAction = MTLStoreActionStore; }
      id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rp];
      [e setRenderPipelineState:ps]; [e setVertexBytes:&spread length:4 atIndex:0]; if (dmode) [e setDepthStencilState:dss];
      for (int k = 0; k < 4; k++) { [e setFragmentTexture:tex[k] atIndex:k]; [e setFragmentSamplerState:smp atIndex:k]; }
      [e setFragmentBytes:&afunc length:4 atIndex:0]; [e setFragmentBytes:&aref length:4 atIndex:1];
      [e setFragmentBytes:&mask length:4 atIndex:18];
      if (bind30) [e setFragmentBytes:texp length:sizeof texp atIndex:30];
      for (int i = 0; i < N; i++) [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6 instanceCount:1 baseInstance:(NSUInteger)i];
      [e endEncoding];
      [cb commit]; [cb waitUntilCompleted];
      if (f >= 0) t[f] = (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
    }
    qsort(t, frames, sizeof *t, cmpd);
    printf("%-22s bind30=%d layout=%u depth=%d x%-5d gpu_ms median %.4f p10 %.4f p90 %.4f\n", (strrchr(argv[1], '/') ? strrchr(argv[1], '/') + 1 : argv[1]), bind30, spread, dmode, N, t[frames / 2], t[frames / 10], t[frames * 9 / 10]);
  }
  return 0;
}

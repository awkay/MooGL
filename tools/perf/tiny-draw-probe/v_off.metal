#include <metal_stdlib>
#include <simd/simd.h>
using namespace metal;
struct mgl_fragment_main_out
{
    float4 o [[color(0)]];
    uint gl_SampleMask [[sample_mask]];
};
struct mgl_fragment_main_in
{
    float2 v_uv [[user(locn0)]];
};
fragment mgl_fragment_main_out mgl_fragment_main(mgl_fragment_main_in in [[stage_in]], constant int& mglAlphaTestFunc [[buffer(0)]], constant float& mglAlphaTestRef [[buffer(1)]], texture2d<float> t0 [[texture(0)]], texture2d<float> t1 [[texture(1)]], texture2d<float> t2 [[texture(2)]], texture2d<float> t3 [[texture(3)]], sampler t0Smplr [[sampler(0)]], sampler t1Smplr [[sampler(1)]], sampler t2Smplr [[sampler(2)]], sampler t3Smplr [[sampler(3)]], constant uint& spvSampleMaskU [[buffer(18)]])
{
    mgl_fragment_main_out out = {};
    out.o = (((t0.sample(t0Smplr, in.v_uv) + t1.sample(t1Smplr, in.v_uv)) + t2.sample(t2Smplr, in.v_uv)) + t3.sample(t3Smplr, in.v_uv)) * 0.25;
    if (mglAlphaTestFunc != 0)
    {
        float mglA = out.o.w;
        float mglR = mglAlphaTestRef;
        bool mglPass = true;
        if (mglAlphaTestFunc == 512)
        {
            mglPass = false;
        }
        else
        {
            if (mglAlphaTestFunc == 513)
            {
                mglPass = mglA < mglR;
            }
            else
            {
                if (mglAlphaTestFunc == 514)
                {
                    mglPass = mglA == mglR;
                }
                else
                {
                    if (mglAlphaTestFunc == 515)
                    {
                        mglPass = mglA <= mglR;
                    }
                    else
                    {
                        if (mglAlphaTestFunc == 516)
                        {
                            mglPass = mglA > mglR;
                        }
                        else
                        {
                            if (mglAlphaTestFunc == 517)
                            {
                                mglPass = mglA != mglR;
                            }
                            else
                            {
                                if (mglAlphaTestFunc == 518)
                                {
                                    mglPass = mglA >= mglR;
                                }
                            }
                        }
                    }
                }
            }
        }
        if (!mglPass)
        {
            discard_fragment();
        }
    }
    out.gl_SampleMask = spvSampleMaskU;
    return out;
}

struct TinyVO { float4 p [[position]]; float2 v_uv [[user(locn0)]]; };
// spread 0: every draw covers tile 0 of a 40x38 grid of a 1920x1200 target;
// spread 1: draw i covers tile i; spread 2: every draw covers the whole target
vertex TinyVO tinyvs(uint vid [[vertex_id]], uint iid [[instance_id]], constant uint& spread [[buffer(0)]]) {
    const float2 c[6] = { float2(0,0), float2(1,0), float2(0,1), float2(1,0), float2(1,1), float2(0,1) };
    TinyVO o; float2 q = c[vid];
    uint tile = spread ? iid % 1520u : 0u;
    float2 cell = float2(float(tile % 40u), float(tile / 40u));
    float2 px = (cell + q) * float2(48.0, 31.0);
    if (spread == 2u) px = q * float2(1920.0, 1200.0);
    o.p = float4(px.x / 1920.0 * 2.0 - 1.0, 1.0 - px.y / 1200.0 * 2.0, 0.0, 1.0); o.v_uv = q; return o;
}

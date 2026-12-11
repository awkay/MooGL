#include <metal_stdlib>
#include <simd/simd.h>
using namespace metal;
struct spvTexParam { float lodBias; uint border; uint2 pad; uint4 borderBits; };
constant spvTexParam spvTexParamNone = { 0.0, 0u, uint2(0u), uint4(0u) };
template<typename T> inline vec<T, 4> spvTexBorder(vec<T, 4> v, constant spvTexParam& p, float3 c) { bool3 o = c < 0.0 || c >= 1.0; if ((((p.border & 1u) != 0u) && o.x) || (((p.border & 2u) != 0u) && o.y) || (((p.border & 4u) != 0u) && o.z)) return as_type<vec<T, 4>>(p.borderBits); return v; }
static inline float spvBorderAxis(float c, float n, bool lin, bool pix) { float u = pix ? c : c * n; if (!lin) return (u >= 0.0 && u < n) ? 1.0 : 0.0; u -= 0.5; float i0 = floor(u); float f = u - i0; return ((i0 >= 0.0 && i0 < n) ? 1.0 - f : 0.0) + ((i0 + 1.0 >= 0.0 && i0 + 1.0 < n) ? f : 0.0); }
static inline float spvBorderCover(constant spvTexParam& p, float3 c, float3 sz, bool lin, bool pix) { float k = 1.0; if ((p.border & 1u) != 0u) k *= spvBorderAxis(c.x, sz.x, lin, pix); if ((p.border & 2u) != 0u) k *= spvBorderAxis(c.y, sz.y, lin, pix); if ((p.border & 4u) != 0u) k *= spvBorderAxis(c.z, sz.z, lin, pix); return k; }
template<typename T> inline vec<T, 4> spvTexBorderF(vec<T, 4> v, constant spvTexParam& p, float3 c, float3 sz, float lod, float levels) { if ((p.border & 7u) == 0u) return v; bool pix = (p.border & 512u) != 0u; float k; if (lod <= 0.0) k = spvBorderCover(p, c, sz, (p.border & 16u) != 0u, pix); else { bool lin = (p.border & 32u) != 0u; uint mip = (p.border >> 6) & 3u; float l = mip == 0u ? 0.0 : clamp(lod, 0.0, max(levels - 1.0, 0.0)); float l0 = mip == 1u ? floor(l + 0.5) : floor(l); k = spvBorderCover(p, c, max(floor(sz / exp2(l0)), float3(1.0)), lin, pix); if (mip == 2u && l0 + 1.0 <= levels - 1.0) k = mix(k, spvBorderCover(p, c, max(floor(sz / exp2(l0 + 1.0)), float3(1.0)), lin, pix), l - l0); } return vec<T, 4>(float4(v) + as_type<float4>(p.borderBits) * (1.0 - k)); }
struct mgl_fragment_main_out
{
    float4 o [[color(0)]];
    uint gl_SampleMask [[sample_mask]];
};
struct mgl_fragment_main_in
{
    float2 v_uv [[user(locn0)]];
};
fragment mgl_fragment_main_out mgl_fragment_main(mgl_fragment_main_in in [[stage_in]], constant int& mglAlphaTestFunc [[buffer(0)]], constant float& mglAlphaTestRef [[buffer(1)]], texture2d<float> t0 [[texture(0)]], texture2d<float> t1 [[texture(1)]], texture2d<float> t2 [[texture(2)]], texture2d<float> t3 [[texture(3)]], sampler t0Smplr [[sampler(0)]], sampler t1Smplr [[sampler(1)]], sampler t2Smplr [[sampler(2)]], sampler t3Smplr [[sampler(3)]], constant spvTexParam* spvTexParams [[buffer(30)]], constant uint& spvSampleMaskU [[buffer(18)]])
{
    mgl_fragment_main_out out = {};
    out.o = (((spvTexBorderF(t0.sample(t0Smplr, in.v_uv, bias(((spvTexParams[0]).lodBias))), spvTexParams[0], float3(in.v_uv.xy, 0.5), float3(float(t0.get_width()), float(t0.get_height()), 1.0), t0.calculate_unclamped_lod(t0Smplr, in.v_uv.xy), float(t0.get_num_mip_levels())) + spvTexBorderF(t1.sample(t1Smplr, in.v_uv, bias(((spvTexParams[1]).lodBias))), spvTexParams[1], float3(in.v_uv.xy, 0.5), float3(float(t1.get_width()), float(t1.get_height()), 1.0), t1.calculate_unclamped_lod(t1Smplr, in.v_uv.xy), float(t1.get_num_mip_levels()))) + spvTexBorderF(t2.sample(t2Smplr, in.v_uv, bias(((spvTexParams[2]).lodBias))), spvTexParams[2], float3(in.v_uv.xy, 0.5), float3(float(t2.get_width()), float(t2.get_height()), 1.0), t2.calculate_unclamped_lod(t2Smplr, in.v_uv.xy), float(t2.get_num_mip_levels()))) + spvTexBorderF(t3.sample(t3Smplr, in.v_uv, bias(((spvTexParams[3]).lodBias))), spvTexParams[3], float3(in.v_uv.xy, 0.5), float3(float(t3.get_width()), float(t3.get_height()), 1.0), t3.calculate_unclamped_lod(t3Smplr, in.v_uv.xy), float(t3.get_num_mip_levels()))) * 0.25;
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

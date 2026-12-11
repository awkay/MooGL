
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

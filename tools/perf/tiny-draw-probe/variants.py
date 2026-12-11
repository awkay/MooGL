#!/usr/bin/env python3
# Derive the single-change variants from v_plain.metal and v_wrapped.metal.
# Usage: variants.py <shader-dir>
import re, sys

d = sys.argv[1]
plain = open(f'{d}/v_plain.metal').read()
wrapped = open(f'{d}/v_wrapped.metal').read()
SAMPLE = r't(\d)\.sample\(t\1Smplr, in\.v_uv, bias\(0\.0\)\)'
MAGENTA = 'float4(1.0, 0.0, 1.0, 1.0)'


def plain_with(name, make):
    out = re.sub(SAMPLE, lambda m: make(m.group(1)), plain)
    assert out != plain, name
    open(f'{d}/{name}.metal', 'w').write(out)


plain_with('v_plain_nobias', lambda i: f't{i}.sample(t{i}Smplr, in.v_uv)')
plain_with('v_plain_dynbias', lambda i: f't{i}.sample(t{i}Smplr, in.v_uv, bias(in.v_uv.x * 0.0))')
plain_with('w_biasonly', lambda i: f't{i}.sample(t{i}Smplr, in.v_uv, bias(spvTexParams[{i}].lodBias))')
plain_with('x_branch', lambda i: f'(((spvTexParams[{i}].border & 7u) == 0u) ? t{i}.sample(t{i}Smplr, in.v_uv) : {MAGENTA})')
plain_with('x_lod', lambda i: f'((t{i}.calculate_unclamped_lod(t{i}Smplr, in.v_uv) < -1000.0) ? {MAGENTA} : t{i}.sample(t{i}Smplr, in.v_uv))')
plain_with('x_size', lambda i: f'((t{i}.get_width() + t{i}.get_height() + t{i}.get_num_mip_levels() == 0u) ? {MAGENTA} : t{i}.sample(t{i}Smplr, in.v_uv))')
plain_with('x_coord', lambda i: f't{i}.sample(t{i}Smplr, in.v_uv + float2(spvSampleMaskU == 12345u ? 1.0 : 0.0))')

out = re.sub(r'bias\(\(\(spvTexParams\[\d\]\)\.lodBias\)\)', 'bias(0.0)', wrapped)
assert out != wrapped
open(f'{d}/w_borderonly.metal', 'w').write(out)

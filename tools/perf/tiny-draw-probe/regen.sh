#!/bin/sh
# Regenerate the probe's shaders from the library's own output. Run from the top of a
# MooGL tree after `make build/libmoogl.dylib bench`, through the machine lock (it draws).
#   tools/perf/machine-lock.py shared -- tools/perf/tiny-draw-probe/regen.sh <out-dir> <option-off-lib-dir>
# <option-off-lib-dir> holds a libmoogl.dylib built with the texture-parameter option off (README).
set -e
P=$(cd "$(dirname "$0")" && pwd)
OUT=$1
OFF=$2
[ -n "$OUT" ] && [ -f "$OFF/libmoogl.dylib" ] || { echo "regen.sh <out-dir> <option-off-lib-dir>" >&2; exit 2; }
mkdir -p "$OUT"
cc -O1 -o "$OUT/fence" "$P/fence.c" -Lbuild -lmoogl -Wl,-rpath,"$(pwd)/build"

# the first fragment function the bench translates: draws_same_state's four-texture shader,
# as SPIRV-Cross printed it (MGL_DEBUG_MSL logs it before the fences)
dump() {
    env DYLD_LIBRARY_PATH="$1" MGL_DEBUG_MSL=1 MGL_LOG_LEVEL=9 MGL_SHADER_CACHE=0 \
        build/mgl_bench --filter draws_same_state --frames 2 --warmup 1 2>&1 |
        awk '/^---- MSL stage 4 ----$/ { p = 1; n++; next } p && /^(---- MSL stage|MGL)/ { p = 0 } p && n == 1' > "$2"
}

# fence as the library does, expand the gl_MGL macros, and append the probe's vertex function
finish() {
    "$OUT/fence" "$1" > "$OUT/fenced.tmp"
    { printf '#include <metal_stdlib>\n#include <simd/simd.h>\n'
      grep -v '^#include' "$OUT/fenced.tmp" | clang -E -P -x c -D gl_MGLTexWrap="$2" - 2>/dev/null
      cat "$P/tinyvs.metal"; } > "$3"
    rm -f "$OUT/fenced.tmp"
}

dump "$(pwd)/build" "$OUT/lib.msl"
dump "$OFF" "$OUT/off.msl"
finish "$OUT/lib.msl" 0 "$OUT/v_plain.metal"
finish "$OUT/lib.msl" 1 "$OUT/v_wrapped.metal"
finish "$OUT/off.msl" 0 "$OUT/v_off.metal"
python3 -I "$P/variants.py" "$OUT"
rm -f "$OUT/fence" "$OUT/lib.msl" "$OUT/off.msl"
ls "$OUT"

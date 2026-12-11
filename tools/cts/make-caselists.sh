#!/bin/bash
# Write the KHR-GL46 case lists from the built glcts.
#
# Usage (from the repository root):
#   tools/cts/make-caselists.sh <out-dir>
#
# Writes, in <out-dir>:
#   KHR-GL46-cases.txt  glcts's own export ("GROUP: ..." and "TEST: ..." lines)
#   all.txt             every KHR-GL46 case, one name per line, sorted
#   main.txt            all.txt without KHR-GL46.texture_cube_map_array.*
#   cube.txt            only KHR-GL46.texture_cube_map_array.*
# texture_cube_map_array runs as a list of its own: in one long run with the rest it exhausts GPU
# memory. Run main.txt and cube.txt separately with tools/cts/run-list.sh.
#
# glcts needs a GL context to enumerate the package, so it loads MooGL: MGL_LIBRARY=<path> picks
# the library (default build/libmoogl.dylib). GLCTS=<path> overrides the glcts binary.
# Lists are sorted with LC_ALL=C, the order tools/cts/parse.py writes results in. glcts does not
# depend on the order of a case list.

set -u
# with CDPATH set, cd prints the directory it found, which would end up in the paths built below
unset CDPATH

if [ $# -ne 1 ]; then
    sed -n '2,19p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
fi

repo=$(cd "$(dirname "$0")/../.." && pwd)
glcts=${GLCTS:-$repo/submodules/VK-GL-CTS/build/external/openglcts/modules/glcts}
lib=${MGL_LIBRARY:-$repo/build/libmoogl.dylib}

if [ ! -x "$glcts" ]; then echo "glcts is not built: $glcts (see docs/ai/conformance.md)" >&2; exit 2; fi
if [ ! -f "$lib" ]; then echo "no such library: $lib" >&2; exit 2; fi

lib_abs=$(cd "$(dirname "$lib")" && echo "$(pwd)/$(basename "$lib")")
mkdir -p "$1" || exit 2
out=$(cd "$1" && pwd)

rm -f "$out/KHR-GL46-cases.txt"
(
    cd "$(dirname "$glcts")" || exit 2
    MGL_LIBRARY_PATH="$lib_abs" ./glcts \
        --deqp-runmode=txt-caselist \
        --deqp-case='KHR-GL46.*' \
        --deqp-caselist-export-file="$out/"'${packageName}-cases.${typeExtension}' \
        --deqp-log-filename="$out/caselist.qpa" \
        --deqp-surface-type=fbo \
        --deqp-surface-width=64 --deqp-surface-height=64 \
        --deqp-watchdog=disable
) > "$out/caselist.log" 2>&1
rc=$?

if [ ! -s "$out/KHR-GL46-cases.txt" ]; then
    echo "glcts wrote no case list (exit $rc); see $out/caselist.log" >&2
    exit 1
fi

grep '^TEST: ' "$out/KHR-GL46-cases.txt" | sed 's/^TEST: //' | LC_ALL=C sort > "$out/all.txt"
grep -v '^KHR-GL46\.texture_cube_map_array\.' "$out/all.txt" > "$out/main.txt"
grep '^KHR-GL46\.texture_cube_map_array\.' "$out/all.txt" > "$out/cube.txt"

for f in all main cube; do
    printf '%-9s %s\n' "$f.txt" "$(wc -l < "$out/$f.txt" | tr -d ' ')"
done

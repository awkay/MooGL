#!/bin/bash
# Run the Khronos GL CTS (glcts) on a case list against a given libmoogl.dylib.
#
# Usage (from the repository root):
#   tools/cts/run-list.sh <libmoogl.dylib> <caselist> <out-dir> [extra glcts args...]
#
#   <libmoogl.dylib>  the library to test, e.g. build/libmoogl.dylib
#   <caselist>        one case name per line, e.g. KHR-GL46.clip_control.initial
#                     (tools/cts/make-caselists.sh writes all.txt, main.txt and cube.txt)
#   <out-dir>         receives TestResults.qpa, stdout.log and results.tsv (name<TAB>status)
#
# Defaults: FBO surface, 64x64, watchdog off, --deqp-gl-config-name=rgba8888d24s8 (the config
# Khronos's must-pass list runs the FBO surface with). CTS_CONFIG=<name> picks another config;
# CTS_CONFIG= (empty) passes none, which gives the CTS's own default config. The baseline in
# tests/conformance/ was taken with rgba8888d24s8.
# GLCTS=<path> overrides the glcts binary (default: the one built in submodules/VK-GL-CTS/build).
#
# glcts runs from its own directory, because it reads its data files relative to the working
# directory. Compare the result with: python3 tools/cts/compare.py <baseline.tsv> <out-dir>/results.tsv
# Do not run this while benchmarking.

set -u
# with CDPATH set, cd prints the directory it found, which would end up in the paths built below
unset CDPATH

if [ $# -lt 3 ]; then
    sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
fi

lib=$1
caselist=$2
out_dir=$3
shift 3

repo=$(cd "$(dirname "$0")/../.." && pwd)
glcts=${GLCTS:-$repo/submodules/VK-GL-CTS/build/external/openglcts/modules/glcts}
config=${CTS_CONFIG-rgba8888d24s8}

abs_file() {
    (cd "$(dirname "$1")" 2>/dev/null && echo "$(pwd)/$(basename "$1")")
}

if [ ! -f "$lib" ]; then echo "no such library: $lib" >&2; exit 2; fi
if [ ! -f "$caselist" ]; then echo "no such case list: $caselist" >&2; exit 2; fi
if [ ! -x "$glcts" ]; then
    echo "glcts is not built: $glcts (see docs/ai/conformance.md)" >&2
    exit 2
fi

lib_abs=$(abs_file "$lib")
list_abs=$(abs_file "$caselist")
mkdir -p "$out_dir" || exit 2
out_abs=$(cd "$out_dir" && pwd)

running=$(pgrep -x glcts)
if [ -n "$running" ]; then
    echo "note: another glcts is running (pid $running); both will be slower, and long runs may run out of GPU memory" >&2
fi

config_arg=""
if [ -n "$config" ]; then
    config_arg="--deqp-gl-config-name=$config"
fi

rm -f "$out_abs/TestResults.qpa"
start=$(date +%s)
(
    cd "$(dirname "$glcts")" || exit 2
    MGL_LIBRARY_PATH="$lib_abs" caffeinate -ims ./glcts \
        --deqp-caselist-file="$list_abs" \
        --deqp-log-filename="$out_abs/TestResults.qpa" \
        --deqp-surface-type=fbo \
        --deqp-surface-width=64 --deqp-surface-height=64 \
        --deqp-watchdog=disable \
        $config_arg ${1+"$@"}
) > "$out_abs/stdout.log" 2>&1
rc=$?
end=$(date +%s)

{
    echo "library  $lib_abs"
    echo "caselist $list_abs ($(wc -l < "$list_abs" | tr -d ' ') cases)"
    echo "config   ${config:-(default)}"
    echo "exit     $rc"
    echo "seconds  $((end - start))"
} | tee "$out_abs/run.txt"

python3 "$repo/tools/cts/parse.py" "$out_abs/results.tsv" "$out_abs/TestResults.qpa"

if ! grep -q '^Test run totals:' "$out_abs/stdout.log"; then
    echo "WARNING: glcts printed no totals (it crashed or was stopped); last lines of stdout.log:" >&2
    tail -5 "$out_abs/stdout.log" >&2
fi
exit $rc

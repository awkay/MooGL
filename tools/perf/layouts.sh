#!/bin/sh
# Relink this tree's built objects into several libmoogl.dylib files whose code sits at different
# addresses, so a per-draw CPU comparison can be made across code layouts (bench-ab.sh with
# ':'-separated library lists).
#
# Usage (from the repository root, after make build/libmoogl.dylib):
#   tools/perf/machine-lock.py shared -- tools/perf/layouts.sh <out-dir> [bytes...]
#
#   <out-dir>  receives <out-dir>/p<bytes>/libmoogl.dylib for each padding
#   bytes      unused code placed first in the link; default 0 64 220 532 4096
#
# Prints the ':'-separated list of the directories made, for bench-ab.sh. The padding is a function
# that is never called; nothing else in the library changes. Code built for one side of an A/B must be
# padded the same way as the other side: pass the same byte counts to both.
set -eu
unset CDPATH

[ $# -ge 1 ] || { sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
out=$1
shift
[ $# -gt 0 ] || set -- 0 64 220 532 4096
[ -f build/libmoogl.dylib ] || { echo "no build/libmoogl.dylib: run from the repository root after make" >&2; exit 2; }
mkdir -p "$out"
out=$(cd "$out" && pwd)

# make's own link command, joined across its continuation lines
link=$(make -n -W build/core/src/error.o build/libmoogl.dylib 2>/dev/null |
       awk '/-dynamiclib/ { p = 1 } p { if (sub(/\\$/, "")) { printf "%s", $0; next } print; exit }')
case "$link" in
    *" -o build/libmoogl.dylib "*) ;;
    *) echo "could not find the library's link command in make -n" >&2; exit 2 ;;
esac

list=""
for n in "$@"; do
    d=$out/p$n
    mkdir -p "$d"
    printf '__attribute__((used, noinline)) static void mgl_layout_pad(void) { __asm__ volatile(".space %s"); }\n' "$n" > "$d/pad.c"
    cc -O2 -arch "$(uname -m)" -c "$d/pad.c" -o "$d/pad.o"
    cmd=$(printf '%s' "$link" | sed "s# -o build/libmoogl.dylib # -o $d/libmoogl.dylib $d/pad.o #")
    eval "$cmd" > /dev/null
    rm -f "$d/pad.c" "$d/pad.o"
    list="$list${list:+:}$d"
done
echo "$list"

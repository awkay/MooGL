#!/bin/bash
# Interleaved A/B rounds of build/mgl_bench against two libmoogl.dylib builds.
#
# Usage (from the repository root):
#   tools/perf/bench-ab.sh [--force] <before-lib-dir> <after-lib-dir> <out-dir> [rounds] [-- mgl_bench args...]
#
#   <before-lib-dir>, <after-lib-dir>  directories each holding a libmoogl.dylib (and, optionally, the
#                                      libglfw.dylib built with it)
#   <out-dir>                          receives before<N>.txt / after<N>.txt (--save files) and .out logs
#   rounds                             default 5; each round runs before, then after
#   -- args                            passed to every mgl_bench run, e.g. -- --filter game_frame
#
# Then summarise:  python3 tools/perf/ab.py <out-dir> <rounds> cpu_ms,frame_ms
#
# Rules this script enforces, because each one has produced a false result before:
#   - macOS strips DYLD_* variables from the environment of a script started through /bin/bash, so
#     DYLD_LIBRARY_PATH is set on the mgl_bench command line here, never inherited from the caller.
#   - Each library is checked to be the one dyld actually loads, and the two must differ.
#   - It refuses to start while glcts, mgl_tests, mgl_bench, make or clang is running (they share the
#     CPU or GPU), unless --force is given. A process that is stopped (frozen by the machine lock's
#     pausable mode) does not count.
# It does not lower its own priority; do not run it under taskpolicy -b, which confines work to the
# efficiency cores. Keep the machine otherwise idle while it runs.

set -u
# with CDPATH set, cd prints the directory it found, which would end up in the paths built below
unset CDPATH

usage() {
    sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
}

force=0
if [ "${1:-}" = "--force" ]; then
    force=1
    shift
fi

[ $# -ge 3 ] || usage

before_dir=$1
after_dir=$2
out_dir=$3
shift 3

rounds=5
if [ $# -gt 0 ] && [ "$1" != "--" ]; then
    rounds=$1
    shift
fi
if [ $# -gt 0 ] && [ "$1" = "--" ]; then
    shift
fi

case "$rounds" in
    ''|*[!0-9]*) echo "rounds must be a positive integer: $rounds" >&2; exit 2 ;;
esac
[ "$rounds" -ge 1 ] || { echo "rounds must be at least 1" >&2; exit 2; }

bench=build/mgl_bench
if [ ! -x "$bench" ]; then
    echo "no $bench here: run from the repository root after make bench" >&2
    exit 2
fi

abs_dir() {
    (cd "$1" 2>/dev/null && pwd)
}

before_abs=$(abs_dir "$before_dir") || { echo "no such directory: $before_dir" >&2; exit 2; }
after_abs=$(abs_dir "$after_dir") || { echo "no such directory: $after_dir" >&2; exit 2; }

for d in "$before_abs" "$after_abs"; do
    if [ ! -f "$d/libmoogl.dylib" ]; then
        echo "no libmoogl.dylib in $d" >&2
        exit 2
    fi
done

if cmp -s "$before_abs/libmoogl.dylib" "$after_abs/libmoogl.dylib"; then
    echo "the two libmoogl.dylib files are identical: this would compare a library with itself" >&2
    [ $force -eq 1 ] || exit 2
fi

# Anything else using the CPU or GPU makes the timings meaningless.
busy=""
for name in glcts mgl_tests mgl_bench make clang; do
    for pid in $(pgrep -x "$name"); do
        # a stopped process (state T) uses nothing: tools/perf/machine-lock.py freezes its
        # pausable jobs, a conformance run for one, while a measurement holds the machine
        case "$(ps -o state= -p "$pid" 2>/dev/null)" in
            T*|"") ;;
            *) busy="$busy $pid" ;;
        esac
    done
done
# another run of this script ("/bin/bash .../bench-ab.sh ..."); not this one, nor the
# subshells it forks, which share its command line
others=$(ps -axo pid=,ppid=,command= | awk -v me=$$ '$1 != me && $2 != me && $4 ~ /bench-ab\.sh$/ { print $1 }')
if [ -n "$others" ]; then
    busy="$busy $others"
fi
if [ -n "$busy" ]; then
    echo "these processes are running and would disturb the timings:" >&2
    for p in $busy; do
        ps -o pid=,command= -p "$p" >&2
    done
    if [ $force -eq 0 ]; then
        echo "stop them, or pass --force to time anyway" >&2
        exit 3
    fi
    echo "--force: timing anyway" >&2
fi

# dyld must load the library from the directory given, not build/libmoogl.dylib.
check_loads() {
    local dir=$1 loaded
    loaded=$(DYLD_PRINT_LIBRARIES=1 DYLD_LIBRARY_PATH="$dir" "$bench" --list 2>&1 >/dev/null |
             grep '/libmoogl\.dylib$' | head -1 | sed 's/^.* \//\//')
    if [ -z "$loaded" ]; then
        echo "could not tell which libmoogl.dylib mgl_bench loads for $dir" >&2
        return 1
    fi
    if [ ! "$loaded" -ef "$dir/libmoogl.dylib" ]; then
        echo "mgl_bench loaded $loaded, not $dir/libmoogl.dylib" >&2
        return 1
    fi
    return 0
}

check_loads "$before_abs" || exit 4
check_loads "$after_abs" || exit 4

mkdir -p "$out_dir" || exit 2
out_abs=$(abs_dir "$out_dir")

{
    echo "before $before_abs"
    echo "after  $after_abs"
    echo "rounds $rounds"
    echo "args   ${*:-}"
    echo "start  $(date '+%Y-%m-%d %H:%M:%S')"
} > "$out_abs/run.txt"

status=0
r=1
while [ "$r" -le "$rounds" ]; do
    for v in before after; do
        if [ "$v" = before ]; then dir=$before_abs; else dir=$after_abs; fi
        # DYLD_LIBRARY_PATH on the command line itself: see the header
        DYLD_LIBRARY_PATH="$dir" "$bench" ${1+"$@"} --save "$out_abs/$v$r.txt" > "$out_abs/$v$r.out" 2>&1
        rc=$?
        echo "round $r $v: exit $rc"
        if [ $rc -ne 0 ]; then
            status=1
            echo "  see $out_abs/$v$r.out" >&2
        fi
    done
    r=$((r + 1))
done

echo "end    $(date '+%Y-%m-%d %H:%M:%S')" >> "$out_abs/run.txt"
echo "done; summarise with: python3 tools/perf/ab.py $out_dir $rounds cpu_ms,frame_ms"
exit $status

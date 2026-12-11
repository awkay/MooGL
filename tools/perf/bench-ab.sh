#!/bin/bash
# Interleaved A/B rounds of build/mgl_bench against two libmoogl.dylib builds.
#
# Usage (from the repository root):
#   tools/perf/bench-ab.sh [--force] [--same] <before-lib-dirs> <after-lib-dirs> <out-dir> [rounds] [-- mgl_bench args...]
#
#   <before-lib-dirs>, <after-lib-dirs>  a directory holding a libmoogl.dylib (and, optionally, the
#                                      libglfw.dylib built with it), or several separated by ':', one
#                                      per code layout of that side (tools/perf/layouts.sh makes them)
#   <out-dir>                          receives before<N>.txt / after<N>.txt (--save files) and .out logs;
#                                      with several layouts, before<N>.<L>.txt / after<N>.<L>.txt
#   rounds                             default 5; each round runs before, then after, layout by layout
#   --same                             allow the two sides to be the same library (an A/A control)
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
same=0
while [ $# -gt 0 ]; do
    case "$1" in
        --force) force=1; shift ;;
        --same) same=1; shift ;;
        *) break ;;
    esac
done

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

# each side: one directory, or several separated by ':' (one per code layout)
side_dirs() {
    local list=$1 d a out=""
    local IFS=:
    for d in $list; do
        a=$(abs_dir "$d") || { echo "no such directory: $d" >&2; return 1; }
        if [ ! -f "$a/libmoogl.dylib" ]; then
            echo "no libmoogl.dylib in $a" >&2
            return 1
        fi
        out="$out${out:+:}$a"
    done
    echo "$out"
}

before_list=$(side_dirs "$before_dir") || exit 2
after_list=$(side_dirs "$after_dir") || exit 2
IFS=: read -r -a before_abs_all <<< "$before_list"
IFS=: read -r -a after_abs_all <<< "$after_list"
if [ ${#before_abs_all[@]} -ne ${#after_abs_all[@]} ]; then
    echo "the two sides must have as many layouts: ${#before_abs_all[@]} and ${#after_abs_all[@]}" >&2
    exit 2
fi
nlayouts=${#before_abs_all[@]}

for ((i = 0; i < nlayouts; i++)); do
    if cmp -s "${before_abs_all[$i]}/libmoogl.dylib" "${after_abs_all[$i]}/libmoogl.dylib"; then
        if [ $same -eq 1 ]; then
            echo "--same: layout $((i + 1)) compares a library with itself (an A/A control)"
        else
            echo "the two libmoogl.dylib files are identical: this would compare a library with itself" >&2
            echo "(pass --same for an A/A control)" >&2
            [ $force -eq 1 ] || exit 2
        fi
    fi
done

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

for d in "${before_abs_all[@]}" "${after_abs_all[@]}"; do
    check_loads "$d" || exit 4
done

mkdir -p "$out_dir" || exit 2
out_abs=$(abs_dir "$out_dir")

{
    echo "before $before_list"
    echo "after  $after_list"
    echo "rounds $rounds"
    echo "args   ${*:-}"
    echo "start  $(date '+%Y-%m-%d %H:%M:%S')"
} > "$out_abs/run.txt"

status=0
r=1
while [ "$r" -le "$rounds" ]; do
    for ((i = 0; i < nlayouts; i++)); do
        # one layout keeps the old names, so ab.py and older notes still read them
        if [ $nlayouts -eq 1 ]; then tag=$r; else tag=$r.$((i + 1)); fi
        for v in before after; do
            if [ "$v" = before ]; then dir=${before_abs_all[$i]}; else dir=${after_abs_all[$i]}; fi
            # DYLD_LIBRARY_PATH on the command line itself: see the header
            DYLD_LIBRARY_PATH="$dir" "$bench" ${1+"$@"} --save "$out_abs/$v$tag.txt" > "$out_abs/$v$tag.out" 2>&1
            rc=$?
            echo "round $tag $v: exit $rc"
            if [ $rc -ne 0 ]; then
                status=1
                echo "  see $out_abs/$v$tag.out" >&2
            fi
        done
    done
    r=$((r + 1))
done

echo "end    $(date '+%Y-%m-%d %H:%M:%S')" >> "$out_abs/run.txt"
echo "done; summarise with: python3 tools/perf/ab.py $out_dir $rounds cpu_ms,frame_ms"
exit $status

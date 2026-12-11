#!/bin/sh
# The five-round interleaved runs behind the texture wrapper design note's tiny-draw numbers.
# Run through the machine lock, exclusive, with nothing else building or testing:
#   tools/perf/machine-lock.py exclusive -- tools/perf/tiny-draw-probe/run.sh <run> <tiny> <shader-dir>
# <run>: forms | halves | parts | fill | coord (README). Prints one line per variant per round.
RUN=$1
TINY=$2
D=$3
[ -x "$TINY" ] && [ -d "$D" ] || { echo "run.sh <forms|halves|parts|fill|coord> <tiny> <shader-dir>" >&2; exit 2; }

one() { # variant bind30 draws layout depth frames
    echo "r$r $1 $("$TINY" "$D/$1.metal" "$3" "$2" "$4" "$5" "$6")"
}

for r in 1 2 3 4 5; do
    case $RUN in
    forms)
        for cfg in "1500 0 1" "6000 0 1" "1520 1 2" "6080 1 2"; do
            set -- $cfg
            n=$1 l=$2 z=$3
            for v in "v_off 0" "v_plain 0" "v_plain_nobias 0" "v_wrapped 1"; do
                set -- $v
                one "$1" "$2" "$n" "$l" "$z" 150
            done
        done ;;
    halves)
        for n in 1520 6080; do
            for v in "v_plain 0" "v_plain_dynbias 0" "w_biasonly 1" "w_borderonly 1" "v_wrapped 1"; do
                set -- $v
                one "$1" "$2" "$n" 1 2 150
            done
        done ;;
    parts)
        for v in "v_plain 0" "x_branch 1" "x_lod 1" "x_size 1" "w_borderonly 1"; do
            set -- $v
            one "$1" "$2" 1520 1 2 150
        done ;;
    fill)
        for v in "v_off 0" "v_plain 0" "x_size 1" "x_branch 1" "w_borderonly 1" "v_wrapped 1"; do
            set -- $v
            one "$1" "$2" 32 2 2 100
        done ;;
    coord)
        for v in "v_plain 0" "x_coord 0" "x_size 1"; do
            set -- $v
            one "$1" "$2" 1520 1 2 150
            one "$1" "$2" 32 2 2 100
        done ;;
    *)
        echo "unknown run $RUN" >&2
        exit 2 ;;
    esac
done

#!/bin/bash
# Download the OpenGL 4.6 and GLSL specifications from the Khronos registry and convert them to
# text for grep.
#
# Usage (from anywhere in the repository):
#   tools/fetch_specs.sh [dir]          # default dir: build/specs (build/ is ignored by git)
#   GLSL_VERSIONS='1.40 3.30 4.60' tools/fetch_specs.sh
#
# Fetches glspec46.core.pdf, glspec46.compatibility.pdf and GLSLangSpec.<v>.pdf for each version in
# GLSL_VERSIONS (default 4.60; the registry has 1.10 1.20 1.30 1.40 1.50 3.30 4.00 4.10 4.20 4.30
# 4.40 4.50 4.60) from https://registry.khronos.org/OpenGL/specs/gl/, and writes a .txt beside each
# with `pdftotext -layout` (Poppler). Files already present are kept; delete one to fetch it again.
# Never commit the PDFs or the text.

set -u
# with CDPATH set, cd prints the directory it found, which would end up in the paths built below
unset CDPATH

base=https://registry.khronos.org/OpenGL/specs/gl
repo=$(cd "$(dirname "$0")/.." && pwd)
dir=${1:-$repo/build/specs}
versions=${GLSL_VERSIONS:-4.60}

mkdir -p "$dir" || exit 2

if ! command -v curl > /dev/null 2>&1; then
    echo "curl is needed" >&2
    exit 2
fi

have_pdftotext=1
if ! command -v pdftotext > /dev/null 2>&1; then
    have_pdftotext=0
fi

files="glspec46.core.pdf glspec46.compatibility.pdf"
for v in $versions; do
    files="$files GLSLangSpec.$v.pdf"
done

status=0
for f in $files; do
    if [ -s "$dir/$f" ]; then
        echo "have    $dir/$f"
    else
        echo "fetch   $base/$f"
        if ! curl -fsSL -o "$dir/$f.part" "$base/$f"; then
            echo "failed  $base/$f" >&2
            rm -f "$dir/$f.part"
            status=1
            continue
        fi
        mv "$dir/$f.part" "$dir/$f"
    fi

    txt="$dir/${f%.pdf}.txt"
    if [ $have_pdftotext -eq 1 ] && [ ! -s "$txt" ]; then
        if pdftotext -layout "$dir/$f" "$txt"; then
            echo "text    $txt"
        else
            echo "pdftotext failed on $dir/$f" >&2
            status=1
        fi
    fi
done

if [ $have_pdftotext -eq 0 ]; then
    echo "pdftotext not found: install Poppler (brew install poppler), then run this again to write the .txt files" >&2
    status=1
fi

echo "specs in $dir"
exit $status

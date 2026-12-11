#!/bin/bash
# Make a second working tree of this repository that can build at once, for work that runs
# beside other work (several agents, or a change you want to keep apart from the main tree).
#
# Usage (from the main working tree):
#   tools/new-worktree.sh <name> [base]
#
#   <name>  the tree is made beside this one as <this-directory>-wt-<name>, on a new branch
#           wt/<name>
#   base    the commit to start from (default: HEAD)
#
# What it does that "git worktree add" does not:
#   - each submodule directory in the new tree is a link to this tree's checkout, so the
#     dependency libraries built once by tools/build_deps.sh are shared and not rebuilt;
#   - git is told not to look at those paths in the new tree, so "git status" stays clean;
#   - the generated sources (not checked in) are copied over.
# The new tree has its own build/ directory. Build it with
#   tools/perf/machine-lock.py shared -- make -j8 build/libmoogl.dylib build/libglfw.dylib tests bench
# (see tools/perf/machine-lock.py: every tree of one clone shares that lock).
#
# Consequences to know:
#   - a change made inside a submodule is seen by every tree. Do not edit a submodule from a
#     linked tree; if a change needs one, make it in a separate clone of that submodule and point
#     the Makefile variables (spirv_cross_lib_path and so on) at it.
#   - never "git add -A" or "git commit -a" in a linked tree; stage paths by name.
# Remove a tree with: git worktree remove --force <path> ; git branch -D wt/<name>

set -u
# with CDPATH set, cd prints the directory it found, which would end up in the paths built below
unset CDPATH

if [ $# -lt 1 ]; then
    sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
fi

name=$1
base=${2:-HEAD}

top=$(git rev-parse --show-toplevel) || exit 2
if [ "$(git rev-parse --git-dir)" != "$(git rev-parse --git-common-dir)" ]; then
    # a linked tree's submodule paths are links already; take the real ones from the main tree
    main=$(cd "$(git rev-parse --git-common-dir)/.." && pwd)
else
    main=$top
fi
dest="${main}-wt-${name}"

if [ -e "$dest" ]; then
    echo "already exists: $dest" >&2
    exit 2
fi

git -C "$main" worktree add -b "wt/$name" "$dest" "$base" || exit 1

subs=$(git -C "$main" config --file .gitmodules --get-regexp '^submodule\..*\.path$' | awk '{ print $2 }')
for s in $subs; do
    [ -d "$main/$s" ] || continue
    # an unpopulated submodule is an empty directory in the new tree
    rmdir "$dest/$s" 2>/dev/null
    if [ -e "$dest/$s" ]; then
        echo "could not replace $dest/$s with a link" >&2
        exit 1
    fi
    ln -s "$main/$s" "$dest/$s" || exit 1
    git -C "$dest" update-index --skip-worktree "$s" || exit 1
done

for f in include/glm_dispatch.h include/mgl.h src/gl_core.c src/glm_dispatch.c; do
    if [ -f "$main/$f" ]; then
        cp "$main/$f" "$dest/$f" || exit 1
    else
        echo "note: $f is not in $main; run make generate in the new tree" >&2
    fi
done

echo "$dest"

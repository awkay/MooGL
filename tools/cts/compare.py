#!/usr/bin/env python3
"""Compare two per-case CTS result files written by tools/cts/parse.py.

Usage:
    python3 tools/cts/compare.py [--subset] <baseline.tsv> <new.tsv>

Prints every case whose status differs ("old -> new  name"), then a count for each
(old, new) pair. A case missing from one side counts as "(missing)": a case missing from the new
run usually means glcts crashed or was stopped before it.

--subset   compare only the cases present in <new.tsv>, for a run of part of the list (one
           group, say) against the full baseline.

Exit status: 0 if no case differs, 1 if any does, 2 on bad usage.
The baseline is tests/conformance/khr-gl46-baseline.tsv.
"""

import collections
import sys

MISSING = "(missing)"


def load(path):
    results = {}
    with open(path) as f:
        for n, line in enumerate(f, 1):
            line = line.rstrip("\n")
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) != 2:
                sys.stderr.write("%s:%d: not name<TAB>status: %r\n" % (path, n, line))
                sys.exit(2)
            results[parts[0]] = parts[1]
    return results


def main(argv):
    args = argv[1:]
    subset = False
    if args and args[0] == "--subset":
        subset = True
        args = args[1:]
    if len(args) != 2:
        sys.stderr.write(__doc__)
        return 2

    old = load(args[0])
    new = load(args[1])
    names = set(new) if subset else set(old) | set(new)

    changed = []
    for name in sorted(names):
        a = old.get(name, MISSING)
        b = new.get(name, MISSING)
        if a != b:
            changed.append((a, b, name))

    for a, b, name in changed:
        print("%s -> %s  %s" % (a, b, name))

    pairs = collections.Counter((a, b) for a, b, _ in changed)
    if changed:
        print()
    print("%d of %d cases differ%s" % (len(changed), len(names), " (subset)" if subset else ""))
    for (a, b), n in sorted(pairs.items(), key=lambda kv: (-kv[1], kv[0])):
        print("  %6d  %s -> %s" % (n, a, b))
    return 1 if changed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

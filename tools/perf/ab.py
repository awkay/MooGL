#!/usr/bin/env python3
"""Summarise interleaved A/B benchmark rounds written by tools/perf/bench-ab.sh.

Usage:
    python3 tools/perf/ab.py <out-dir> <rounds> <metric[,metric...]>

Reads <out-dir>/before<N>.txt and <out-dir>/after<N>.txt for N = 1..rounds (the files
`build/mgl_bench --save` writes: lines "BENCH <scenario> <metric> <value>") and prints, for each
scenario and metric, the median before, the median after, and the change in percent.

Metrics are the names in the saved files: cpu_ms, thread_cpu_ms, frame_ms (and their _p10/_p90),
fps, swap_ms, drain_ms for the windowed scenario, and stat_<counter> such as stat_render_passes,
stat_commits, stat_gpu_waits. Use "all" for every metric present.

A negative change is lower (faster, for times). Medians of 5 or more interleaved rounds are the
numbers to quote; one round proves nothing.
"""

import collections
import os
import statistics
import sys


def main(argv):
    if len(argv) != 4:
        sys.stderr.write(__doc__)
        return 2

    out_dir, rounds_arg, metrics_arg = argv[1], argv[2], argv[3]
    try:
        rounds = int(rounds_arg)
    except ValueError:
        sys.stderr.write("rounds must be an integer: %s\n" % rounds_arg)
        return 2
    want_all = metrics_arg == "all"
    metrics = set(metrics_arg.split(","))

    values = collections.defaultdict(lambda: {"before": [], "after": []})
    missing = []
    for side in ("before", "after"):
        for r in range(1, rounds + 1):
            path = os.path.join(out_dir, "%s%d.txt" % (side, r))
            if not os.path.exists(path):
                missing.append(path)
                continue
            with open(path) as f:
                for line in f:
                    p = line.split()
                    if len(p) == 4 and p[0] == "BENCH" and (want_all or p[2] in metrics):
                        values[(p[1], p[2])][side].append(float(p[3]))

    if missing:
        sys.stderr.write("missing (a failed or unfinished round?):\n  %s\n" % "\n  ".join(missing))

    if not values:
        sys.stderr.write("no BENCH lines for %s in %s\n" % (metrics_arg, out_dir))
        return 1

    print("%-30s %-24s %10s %10s %8s %s" % ("scenario", "metric", "before", "after", "change", "rounds"))
    for (scenario, metric) in sorted(values, key=lambda k: (k[1], k[0])):
        v = values[(scenario, metric)]
        b = statistics.median(v["before"]) if v["before"] else None
        a = statistics.median(v["after"]) if v["after"] else None
        if b is None or a is None:
            change = "n/a"
        elif b == 0:
            change = "n/a" if a == 0 else "new"
        else:
            change = "%+.1f%%" % ((a / b - 1.0) * 100.0)
        print("%-30s %-24s %10s %10s %8s %d/%d" % (
            scenario, metric,
            "-" if b is None else "%.3f" % b,
            "-" if a is None else "%.3f" % a,
            change, len(v["before"]), len(v["after"])))
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

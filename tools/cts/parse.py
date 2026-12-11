#!/usr/bin/env python3
"""Per-case results from glcts TestResults.qpa logs.

Usage:
    python3 tools/cts/parse.py <out.tsv> <TestResults.qpa> [more.qpa ...]

Writes <out.tsv>: one line per case, "name<TAB>status", sorted by name. Status is the qpa's
StatusCode (Pass, Fail, NotSupported, QualityWarning, CompatibilityWarning, InternalError,
ResourceError, Crash, Timeout, ...), or "Terminated:<reason>" for a case the harness cut short.
A case that appears in several logs takes its status from the last one given, so a rerun of
part of a list can be laid over the full run. Prints a count per status.

Per-case results come from the qpa rather than glcts's summary, because the qpa survives a crash
part way through a run: every case before the crash still has its result.
"""

import collections
import re
import sys

STATUS = re.compile(r'StatusCode="([^"]+)"')


def parse(paths):
    results = {}
    for path in paths:
        name = None
        with open(path, errors="replace") as f:
            for line in f:
                if line.startswith("#beginTestCaseResult "):
                    name = line.split(" ", 1)[1].strip()
                elif name and 'StatusCode="' in line:
                    m = STATUS.search(line)
                    if m:
                        results[name] = m.group(1)
                        name = None
                elif line.startswith("#terminateTestCaseResult"):
                    if name:
                        reason = line.split(" ", 1)[1].strip() if " " in line else ""
                        results[name] = "Terminated:" + reason
                        name = None
    return results


def main(argv):
    if len(argv) < 3:
        sys.stderr.write(__doc__)
        return 2
    results = parse(argv[2:])
    with open(argv[1], "w") as out:
        for name in sorted(results):
            out.write("%s\t%s\n" % (name, results[name]))
    counts = collections.Counter(results.values())
    for status, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        print("%-24s %d" % (status, n))
    print("%-24s %d" % ("total", len(results)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

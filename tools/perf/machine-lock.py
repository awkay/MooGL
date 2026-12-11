#!/usr/bin/env python3
"""Share one machine between several worktrees without spoiling each other's timings.

Usage (from any worktree of this repository):
  tools/perf/machine-lock.py shared    [options] -- <command> [args...]
  tools/perf/machine-lock.py exclusive [options] -- <command> [args...]
  tools/perf/machine-lock.py pausable  [options] -- <command> [args...]
  tools/perf/machine-lock.py status

  shared     for anything that loads the CPU or GPU but is not a measurement: make, mgl_tests,
             test_window, glcts. Any number of shared holders run at the same time.
  exclusive  for a measurement: mgl_bench, tools/perf/bench-ab.sh, a GPU probe. It runs alone:
             it waits for every shared holder to finish, and nothing else starts until it is done.
  pausable   for a long job that can be frozen without harm: a conformance run, a long build.
             It runs beside shared holders and never keeps a measurement waiting: while an
             exclusive holder runs, the job is suspended (SIGSTOP to its process group) and it is
             resumed afterwards. Do not use it for anything that watches the clock, such as the
             unit suite, whose timeouts would fire while it is frozen.
  status     print who holds the lock and who is waiting.

Options:
  --label TEXT      a name for the holder in status output and the log (default: the worktree's
                    directory name)
  --max-wait SECS   give up (exit 75) if the lock is not obtained in this time (default 7200)
  --no-quiet-check  exclusive only: do not wait for the processes named below to go away

The lock lives in the repository's common git directory, so every worktree of one clone shares it
and nothing else on the machine does. It is a pair of flock(2) locks: the kernel drops them when
the holder dies, so a crashed run cannot leave the machine locked. The two kinds take turns: a
waiting exclusive holder blocks shared jobs that arrive after it, so a benchmark is not starved by
a stream of builds, and it lets shared jobs that were waiting before it arrived start first, so
builds are not starved by a queue of benchmarks. Keep each exclusive run short (a few minutes):
everything else waits for it.

An exclusive holder also waits for two kinds of process that would disturb a timing:
  - glcts, mgl_tests or mgl_bench started outside the lock (by exact process name). It checks for
    them once it has the lock, when anything of that name still running cannot be a holder, and
    waits for them to end while keeping the lock.
  - programs that never take the lock and may run for a long time: those named in MGL_LOCK_QUIET
    (a comma-separated list of patterns for pgrep -f; default "JavaAppLauncher", the game this
    work was done for). It waits for these before it asks for the lock, so builds are not held up
    meanwhile, and gives the lock back if one appears while it was waiting.

macOS removes DYLD_* variables from the environment of a system binary, and this script starts
through one. Set them inside the command, e.g.
  tools/perf/machine-lock.py exclusive -- env DYLD_LIBRARY_PATH=/some/dir build/mgl_bench
or use a script that sets them itself (tools/perf/bench-ab.sh does).

The exit status is the command's own, 75 when the wait ran out, 2 for a usage error.
"""

import errno
import fcntl
import json
import os
import signal
import subprocess
import sys
import time

DEFAULT_QUIET = "JavaAppLauncher"
STRAYS = ("glcts", "mgl_tests", "mgl_bench")
POLL = 2.0
REPORT_EVERY = 60.0


def common_dir():
    try:
        out = subprocess.run(["git", "rev-parse", "--git-common-dir"], capture_output=True,
                             text=True, check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        sys.stderr.write("machine-lock: not inside a git repository\n")
        sys.exit(2)
    return os.path.abspath(out)


def worktree_name():
    try:
        top = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True,
                             text=True, check=True).stdout.strip()
        return os.path.basename(top)
    except (subprocess.CalledProcessError, FileNotFoundError):
        return os.path.basename(os.getcwd())


class Lock:
    def __init__(self):
        self.dir = os.path.join(common_dir(), "moogl-machine-lock")
        os.makedirs(os.path.join(self.dir, "holders"), exist_ok=True)
        os.makedirs(os.path.join(self.dir, "waiters"), exist_ok=True)
        os.makedirs(os.path.join(self.dir, "pausable"), exist_ok=True)
        self.gate = open(os.path.join(self.dir, "gate"), "a")
        self.main = open(os.path.join(self.dir, "main"), "a")
        self.log = os.path.join(self.dir, "log")

    def note(self, kind, info):
        path = os.path.join(self.dir, kind, str(os.getpid()))
        with open(path, "w") as f:
            json.dump(info, f)
        return path

    def forget(self, kind):
        try:
            os.unlink(os.path.join(self.dir, kind, str(os.getpid())))
        except FileNotFoundError:
            pass

    def listed(self, kind):
        found = []
        d = os.path.join(self.dir, kind)
        for name in sorted(os.listdir(d)):
            path = os.path.join(d, name)
            try:
                pid = int(name)
                os.kill(pid, 0)
            except (ValueError, ProcessLookupError):
                try:
                    os.unlink(path)  # left by a holder that died
                except FileNotFoundError:
                    pass
                continue
            except PermissionError:
                pass
            try:
                with open(path) as f:
                    info = json.load(f)
            except (OSError, ValueError):
                continue
            info["pid"] = pid
            found.append(info)
        return found

    def append_log(self, text):
        with open(self.log, "a") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + text + "\n")


def try_flock(f, how):
    try:
        fcntl.flock(f, how | fcntl.LOCK_NB)
        return True
    except OSError as e:
        if e.errno in (errno.EWOULDBLOCK, errno.EAGAIN):
            return False
        raise


def describe(info):
    age = int(time.time() - info.get("since", time.time()))
    return "%-9s %-22s pid %-6d %4ds  %s" % (info.get("mode", "?"), info.get("label", "?"),
                                             info["pid"], age, info.get("command", ""))


def noisy(patterns):
    """Processes outside the lock that would disturb a timing: a list of 'pid command' lines."""
    lines = []
    me = os.getpid()
    for pat in patterns:
        if not pat:
            continue
        out = subprocess.run(["pgrep", "-fl", pat], capture_output=True, text=True).stdout
        for line in out.splitlines():
            pid = line.split(" ", 1)[0]
            if pid.isdigit() and int(pid) != me and "machine-lock.py" not in line and "pgrep" not in line:
                lines.append(line[:160])
    return lines


def strays():
    """glcts, mgl_tests or mgl_bench running now: 'pid name' lines. Only meaningful while this
    process holds the lock exclusively, when none of them can belong to a holder."""
    lines = []
    for name in STRAYS:
        out = subprocess.run(["pgrep", "-x", name], capture_output=True, text=True).stdout
        for pid in out.split():
            # a frozen pausable job (state T) is not using the machine
            state = subprocess.run(["ps", "-o", "state=", "-p", pid], capture_output=True, text=True).stdout
            if not state.strip().startswith("T"):
                lines.append("%s %s" % (pid, name))
    return lines


def status(lock):
    holders = lock.listed("holders")
    waiters = lock.listed("waiters")
    pausable = lock.listed("pausable")
    if not holders and not waiters and not pausable:
        print("free")
    for h in holders:
        print("holds  " + describe(h))
    for h in pausable:
        print(("frozen " if h.get("paused") else "runs   ") + describe(h))
    for w in waiters:
        print("waits  " + describe(w))
    return 0


def names_cube_cases(command):
    """True if a file named on the command line (a case list) holds cube-map-array CTS cases."""
    for arg in command:
        for word in arg.split():
            try:
                if os.path.isfile(word) and os.path.getsize(word) < 8 << 20:
                    with open(word, "rb") as f:
                        if b"KHR-GL46.texture_cube_map_array" in f.read():
                            return True
            except OSError:
                pass
    return False


def exclusive_holder(lock):
    for h in lock.listed("holders"):
        if h.get("mode") == "exclusive":
            return h
    return None


def run_pausable(lock, info, command, max_wait):
    """Run the command in a process group of its own, frozen whenever an exclusive holder runs."""
    start = time.time()
    last_report = 0.0
    while True:
        # The gate is held by an exclusive holder from before it has the machine until it is
        # listed as a holder, so a job that registers under the gate is always seen by it.
        if try_flock(lock.gate, fcntl.LOCK_EX):
            if exclusive_holder(lock) is None:
                break
            fcntl.flock(lock.gate, fcntl.LOCK_UN)
        if time.time() - start > max_wait:
            sys.stderr.write("machine-lock: gave up after %ds\n" % int(time.time() - start))
            return 75
        if time.time() - last_report >= REPORT_EVERY:
            last_report = time.time()
            sys.stderr.write("machine-lock: %s waiting %ds for a measurement to finish\n"
                             % (info["label"], int(time.time() - start)))
            sys.stderr.flush()
        time.sleep(POLL)

    info["since"] = time.time()
    info["paused"] = False
    child = subprocess.Popen(command, start_new_session=True)
    lock.note("pausable", info)
    fcntl.flock(lock.gate, fcntl.LOCK_UN)
    lock.append_log("start %-9s %-22s waited %4ds  %s" % ("pausable", info["label"],
                                                         int(info["since"] - start), info["command"]))

    def to_group(sig):
        try:
            os.killpg(child.pid, sig)
        except ProcessLookupError:
            pass

    def passed_on(sig, _frame):
        to_group(signal.SIGCONT)
        to_group(sig)

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, passed_on)

    frozen_for = 0.0
    frozen_at = None
    while child.poll() is None:
        busy = exclusive_holder(lock) is not None
        if busy and not info["paused"]:
            to_group(signal.SIGSTOP)
            info["paused"] = True
            frozen_at = time.time()
            lock.note("pausable", info)
        elif not busy and info["paused"]:
            to_group(signal.SIGCONT)
            info["paused"] = False
            frozen_for += time.time() - frozen_at
            lock.note("pausable", info)
        time.sleep(0.25)
    to_group(signal.SIGCONT)  # anything the command left behind in its group
    rc = child.returncode
    lock.forget("pausable")
    lock.append_log("end   %-9s %-22s ran    %4ds  frozen %ds  exit %d"
                    % ("pausable", info["label"], int(time.time() - info["since"]), int(frozen_for), rc))
    return rc if rc >= 0 else 128 - rc


def wait_for_frozen(lock, limit=15.0):
    """After taking the machine exclusively: give every pausable job time to freeze."""
    end = time.time() + limit
    while time.time() < end:
        if all(h.get("paused") for h in lock.listed("pausable")):
            return
        time.sleep(0.1)
    sys.stderr.write("machine-lock: a pausable job did not freeze in %ds; measuring anyway\n" % int(limit))


def main(argv):
    if len(argv) >= 2 and argv[1] == "status":
        return status(Lock())
    if len(argv) < 2 or argv[1] not in ("shared", "exclusive", "pausable") or "--" not in argv:
        sys.stderr.write(__doc__)
        return 2

    mode = argv[1]
    split = argv.index("--")
    opts = argv[2:split]
    command = argv[split + 1:]
    if not command:
        sys.stderr.write("machine-lock: no command after --\n")
        return 2

    label = worktree_name()
    max_wait = 7200.0
    quiet_check = True
    i = 0
    while i < len(opts):
        if opts[i] == "--label" and i + 1 < len(opts):
            label = opts[i + 1]
            i += 2
        elif opts[i] == "--max-wait" and i + 1 < len(opts):
            max_wait = float(opts[i + 1])
            i += 2
        elif opts[i] == "--no-quiet-check":
            quiet_check = False
            i += 1
        else:
            sys.stderr.write("machine-lock: unknown option %s\n" % opts[i])
            return 2

    # Two mistakes this script can catch, each of which has stalled or damaged other work here.
    text = " ".join(command)
    if mode != "exclusive" and names_cube_cases(command):
        sys.stderr.write("machine-lock: this run includes KHR-GL46.texture_cube_map_array cases, which can hang\n"
                         "the GPU and discard other processes' work; run them alone with 'exclusive'\n")
        return 2
    if mode == "shared" and ("glcts" in text or "run-list.sh" in text or "make cts" in text):
        sys.stderr.write("machine-lock: a conformance run under 'shared' keeps every benchmark waiting; "
                         "running it as 'pausable'\n")
        mode = "pausable"

    lock = Lock()
    info = {"mode": mode, "label": label, "command": text[:200], "since": time.time()}
    if mode == "pausable":
        return run_pausable(lock, info, command, max_wait)
    lock.note("waiters", info)
    patterns = os.environ.get("MGL_LOCK_QUIET", DEFAULT_QUIET).split(",")
    patterns = [p.strip() for p in patterns]
    start = time.time()
    last_report = 0.0
    have_gate = False

    def waited_too_long():
        return time.time() - start > max_wait

    def report(what):
        nonlocal last_report
        now = time.time()
        if now - last_report >= REPORT_EVERY:
            last_report = now
            sys.stderr.write("machine-lock: %s waiting %ds for %s\n" % (label, int(now - start), what))
            for h in lock.listed("holders"):
                sys.stderr.write("  holds  " + describe(h) + "\n")
            sys.stderr.flush()

    try:
        while True:
            if waited_too_long():
                sys.stderr.write("machine-lock: gave up after %ds\n" % int(time.time() - start))
                return 75
            if mode == "exclusive" and quiet_check and not have_gate:
                others = noisy(patterns)
                if others:
                    report("these to finish: " + "; ".join(others))
                    time.sleep(POLL)
                    continue
            if mode == "exclusive" and not have_gate:
                # Take turns: shared jobs that were already waiting when this one arrived go
                # first, or a steady queue of measurements would keep every build out.
                older = [w for w in lock.listed("waiters")
                         if w.get("mode") == "shared" and w.get("since", 0) < info["since"]]
                if older:
                    report("%d older shared job(s) to start" % len(older))
                    time.sleep(POLL)
                    continue
            if not have_gate:
                if not try_flock(lock.gate, fcntl.LOCK_EX):
                    report("the gate")
                    time.sleep(POLL)
                    continue
                have_gate = True
            # The gate is held: no new holder of either kind can get in ahead of this one.
            if try_flock(lock.main, fcntl.LOCK_EX if mode == "exclusive" else fcntl.LOCK_SH):
                if mode == "exclusive" and quiet_check:
                    if noisy(patterns):
                        # something started while this was waiting for the holders to drain
                        fcntl.flock(lock.main, fcntl.LOCK_UN)
                        fcntl.flock(lock.gate, fcntl.LOCK_UN)
                        have_gate = False
                        continue
                break
            report("the machine")
            time.sleep(POLL)
    finally:
        lock.forget("waiters")

    waited = int(time.time() - start)
    info["since"] = time.time()
    lock.note("holders", info)
    fcntl.flock(lock.gate, fcntl.LOCK_UN)
    if mode == "exclusive":
        wait_for_frozen(lock)
        if quiet_check:
            left = strays()
            while left and not waited_too_long():
                report("these, started outside the lock, to finish: " + "; ".join(left))
                time.sleep(POLL)
                left = strays()
            if left:
                lock.forget("holders")
                sys.stderr.write("machine-lock: gave up after %ds\n" % int(time.time() - start))
                return 75
    lock.append_log("start %-9s %-22s waited %4ds  %s" % (mode, label, waited, info["command"]))

    # The lock files must not leak into the command: a child that outlives this script (a daemon
    # the command starts, say) would otherwise keep the machine locked.
    child = subprocess.Popen(command, pass_fds=())
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda s, _f: child.send_signal(s))
    rc = child.wait()
    lock.forget("holders")
    lock.append_log("end   %-9s %-22s ran    %4ds  exit %d" % (mode, label, int(time.time() - info["since"]), rc))
    return rc if rc >= 0 else 128 - rc


if __name__ == "__main__":
    sys.exit(main(sys.argv))

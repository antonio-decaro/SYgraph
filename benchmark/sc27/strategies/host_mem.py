#!/usr/bin/env python3
"""Runs one command and records the peak host memory (resident set) of its process tree.

The peak is the kernel's own figure (ru_maxrss of the waited-for children, the same as GNU time's "Maximum resident set
size"). /proc is also polled every --interval seconds so that a command whose resident set exceeds --limit-gb is killed
(exit code 137, reported as OOM) before it can push the host into swap or the OOM killer, and one that runs longer than
--timeout seconds is killed (exit code 124). The command's output passes through unchanged; the result is printed last
on stderr as

    HOST_MEM peak_rss_mb=<MB> limit_hit=<0|1> exit=<code>

Usage: host_mem.py [--interval 0.02] [--timeout 1800] [--limit-gb 160] -- command args...
"""

import argparse
import os
import resource
import signal
import subprocess
import sys
import threading
import time


def tree_rss_kb(pid):
    """Resident set of pid and its descendants, in kB, from /proc."""
    children, rss = {}, {}
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/stat") as f:
                fields = f.read().rsplit(")", 1)[1].split()
            children.setdefault(int(fields[1]), []).append(int(entry))
            rss[int(entry)] = int(fields[21]) * (os.sysconf("SC_PAGE_SIZE") // 1024)
        except (OSError, IndexError, ValueError):
            continue
    total, stack = 0, [pid]
    while stack:
        p = stack.pop()
        total += rss.get(p, 0)
        stack.extend(children.get(p, []))
    return total


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--interval", type=float, default=0.02, help="polling interval in seconds")
    ap.add_argument("--timeout", type=float, default=1800, help="seconds before the command is killed")
    ap.add_argument("--limit-gb", type=float, default=160, help="resident set (GB) at which the command is killed")
    ap.add_argument("command", nargs=argparse.REMAINDER)
    args = ap.parse_args()
    cmd = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not cmd:
        ap.error("no command given")

    limit_kb = args.limit_gb * 1024 * 1024
    state = {"limit_hit": False, "timeout": False}
    done = threading.Event()
    proc = subprocess.Popen(cmd, start_new_session=True)
    start = time.monotonic()

    def poll():
        while not done.is_set():
            if tree_rss_kb(proc.pid) > limit_kb:
                state["limit_hit"] = True
                os.killpg(proc.pid, signal.SIGKILL)
                return
            if time.monotonic() - start > args.timeout:
                state["timeout"] = True
                os.killpg(proc.pid, signal.SIGKILL)
                return
            time.sleep(args.interval)

    t = threading.Thread(target=poll, daemon=True)
    t.start()
    code = proc.wait()
    done.set()
    t.join()
    peak_mb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024.0
    if state["timeout"]:
        code = 124
    elif state["limit_hit"]:
        code = 137
    print(f"HOST_MEM peak_rss_mb={peak_mb:.1f} limit_hit={int(state['limit_hit'])} exit={code}", file=sys.stderr)
    sys.exit(code)


if __name__ == "__main__":
    main()

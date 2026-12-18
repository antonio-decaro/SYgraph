#!/usr/bin/env python3
"""Runs one command and records the peak GPU memory of its processes.

NVML is polled every --interval seconds (default 0.02); the device memory that NVML attributes to the command's process
(or its children) is the per-process figure, and the growth of the device's used memory since the command started is
reported as a cross-check. The command's output passes through unchanged; the peak is printed last on stderr as

    GPU_MEM peak_process_mb=<MB> peak_device_delta_mb=<MB> samples=<k> exit=<code>

and, with --json, written to a file. A command that runs longer than --timeout seconds is killed (exit code 124).

Usage: gpu_mem.py [--gpu 0] [--interval 0.02] [--timeout 1800] [--json out.json] -- command args...
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time

import pynvml


def descendants(pid):
    """pid and every process below it, from /proc."""
    children = {}
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/stat") as f:
                ppid = int(f.read().rsplit(")", 1)[1].split()[1])
        except (OSError, IndexError, ValueError):
            continue
        children.setdefault(ppid, []).append(int(entry))
    out, stack = set(), [pid]
    while stack:
        p = stack.pop()
        out.add(p)
        stack.extend(children.get(p, []))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu", type=int, default=int(os.environ.get("BENCH_GPU", 0)), help="NVML device index")
    ap.add_argument("--interval", type=float, default=0.02, help="polling interval in seconds")
    ap.add_argument("--timeout", type=float, default=1800, help="seconds before the command is killed")
    ap.add_argument("--json", help="also write the measurement to this file")
    ap.add_argument("command", nargs=argparse.REMAINDER)
    args = ap.parse_args()
    cmd = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not cmd:
        ap.error("no command given")

    pynvml.nvmlInit()
    dev = pynvml.nvmlDeviceGetHandleByIndex(args.gpu)
    base_used = pynvml.nvmlDeviceGetMemoryInfo(dev).used
    peak = {"process": 0, "device": 0, "samples": 0}
    done = threading.Event()

    proc = subprocess.Popen(cmd, start_new_session=True)

    def poll():
        tick = 0
        pids = {proc.pid}
        while not done.is_set():
            if tick % 25 == 0:  # refresh the process tree every ~0.5 s
                pids = descendants(proc.pid)
            tick += 1
            try:
                used = sum(p.usedGpuMemory or 0 for p in pynvml.nvmlDeviceGetComputeRunningProcesses(dev) if p.pid in pids)
                dev_used = pynvml.nvmlDeviceGetMemoryInfo(dev).used
            except pynvml.NVMLError:
                used, dev_used = 0, base_used
            peak["process"] = max(peak["process"], used)
            peak["device"] = max(peak["device"], dev_used - base_used)
            peak["samples"] += 1
            time.sleep(args.interval)

    poller = threading.Thread(target=poll, daemon=True)
    poller.start()
    try:
        code = proc.wait(timeout=args.timeout)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
        code = 124
    done.set()
    poller.join()
    pynvml.nvmlShutdown()

    mb = 1 << 20
    result = {
        "peak_process_mb": round(peak["process"] / mb, 1),
        "peak_device_delta_mb": round(peak["device"] / mb, 1),
        "samples": peak["samples"],
        "exit": code,
        "command": cmd,
    }
    sys.stdout.flush()
    print(
        f"GPU_MEM peak_process_mb={result['peak_process_mb']} peak_device_delta_mb={result['peak_device_delta_mb']} "
        f"samples={result['samples']} exit={code}",
        file=sys.stderr,
    )
    if args.json:
        with open(args.json, "w") as f:
            json.dump(result, f, indent=2)
    return code


if __name__ == "__main__":
    sys.exit(main())

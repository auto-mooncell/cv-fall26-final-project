"""Gap filler for our own workspace allocations (2026-10-26): burn every GPU of the allocation that has no other
compute process on it, also while a task runs.

workspace_loop_multi.sh burns only while the queue is empty and stops the burn on all GPUs when a task starts, so a
single-GPU or CPU-only task left the other GPUs idle (workspace_h: 5% mean for an hour on 10/25). This process polls
NVML every 5 s: a GPU with no compute process except its own burn gets a gpu_burn.py child; as soon as any other
process (a task or the loop's own burn) appears there, the child is stopped. Logs on/off switches to
WS/logs/gap_fill.log. Started once per allocation by the queue task 000_gap_fill.sh (pid file WS/gap_fill.pid).
"""
import os
import signal
import subprocess
import sys
import time

import pynvml

ROOT = "/path/to/project"
WS = sys.argv[1]
PY = sys.executable
pynvml.nvmlInit()
n = pynvml.nvmlDeviceGetCount()
handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(n)]
kids = {}
running = True


def stop(*_):
    global running
    running = False


signal.signal(signal.SIGTERM, stop)
signal.signal(signal.SIGINT, stop)


def log(msg):
    print(time.strftime("%F %T"), msg, flush=True)


log(f"gap fill start, {n} GPUs, job {os.environ.get('SLURM_JOB_ID')}")
while running:
    if os.path.exists(os.path.join(WS, "STOP")):
        break
    for i, h in enumerate(handles):
        k = kids.get(i)
        if k is not None and k.poll() is not None:
            kids.pop(i)
            k = None
        try:
            procs = {p.pid for p in pynvml.nvmlDeviceGetComputeRunningProcesses(h)}
        except pynvml.NVMLError:
            continue
        others = procs - ({k.pid} if k is not None else set())
        if others and k is not None:
            k.terminate()
            try:
                k.wait(timeout=30)
            except subprocess.TimeoutExpired:
                k.kill()
            kids.pop(i)
            log(f"GPU {i}: other process {sorted(others)[:3]}, filler off")
        elif not others and k is None:
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(i))
            kids[i] = subprocess.Popen([PY, f"{ROOT}/scripts/workspace/gpu_burn.py"], env=env,
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            log(f"GPU {i}: idle, filler on")
    time.sleep(5)
for k in kids.values():
    k.terminate()
log("gap fill exit")

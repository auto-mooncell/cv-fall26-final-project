"""Gap filler for our own workspace allocations (2026-10-26): burn every GPU of the allocation that has no other
compute process on it, also while a task runs.

workspace_loop_multi.sh burns only while the queue is empty and stops the burn on all GPUs when a task starts, so a
single-GPU or CPU-only task left the other GPUs idle (workspace_h: 5% mean for an hour on 10/25). This process polls
NVML every 5 s: a GPU with no compute process except its own burn gets a gpu_burn.py child; when another process (a task or
the loop's own burn) is there, the child is switched to gpu_topup.py, which fills only that process's stalls (NVML
per-process SM utilisation below TOPUP_LOW; 2026-10-26, a workspace was reclaimed while training ran at 72-85%). Logs on/off switches to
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
kmode = {}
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
        mine = {k.pid} if k is not None else set()
        others = procs - mine
        mode = "topup" if others else "burn"  # with a task on the GPU: only fill its stalls (gpu_topup.py)
        if k is not None and kmode.get(i) != mode:
            k.terminate()
            try:
                k.wait(timeout=30)
            except subprocess.TimeoutExpired:
                k.kill()
            kids.pop(i)
            k = None
        if k is None:
            env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(i), TOPUP_GPU=str(i))  # NVML order
            script = "gpu_topup.py" if mode == "topup" else "gpu_burn.py"
            kids[i] = subprocess.Popen([PY, f"{ROOT}/scripts/workspace/{script}"], env=env,
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            kmode[i] = mode
            log(f"GPU {i}: {'task ' + str(sorted(others)[:3]) + ', top-up on' if others else 'idle, full burn on'}")
    time.sleep(5)
for k in kids.values():
    k.terminate()
log("gap fill exit")

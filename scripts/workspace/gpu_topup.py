"""Top-up burn next to a running task on the same GPU (2026-10-26, after a workspace was reclaimed for low usage while
training ran at 72-85% with data-loading stalls).

Every 0.1 s: NVML per-process SM utilisation of the OTHER processes on this GPU over the last ~0.5 s; if it is below
LOW (default 75%), the task is stalled (data loading, CPU work, eval set-up) and a short burst (BURST, default 0.05 s)
of BF16 matmuls fills the gap; otherwise sleep. The task keeps the GPU when it is busy, and stalls no longer show as
idle time. 2026-10-27: LOW 90 / 0.15 s bursts slowed training by ~30% (VACE LoRA 11.4 -> 14.9 s/step) because the
GPU time-slices between processes; a lower threshold and shorter bursts yield to the task sooner.
Started and stopped by gap_fill.py; stopped by SIGTERM.
"""
import os
import signal
import time

import pynvml
import torch

LOW = float(os.environ.get("TOPUP_LOW", "75"))
BURST = float(os.environ.get("TOPUP_BURST", "0.05"))
running = True


def stop(*_):
    global running
    running = False


signal.signal(signal.SIGTERM, stop)
signal.signal(signal.SIGINT, stop)
pynvml.nvmlInit()
idx = int(os.environ.get("TOPUP_GPU", "0"))
h = pynvml.nvmlDeviceGetHandleByIndex(idx)
me = os.getpid()
n = 4096
a = torch.randn(n, n, device="cuda", dtype=torch.bfloat16)
b = torch.randn(n, n, device="cuda", dtype=torch.bfloat16)
print(time.strftime("%F %T"), "topup start on GPU", idx, flush=True)
while running:
    try:
        s = pynvml.nvmlDeviceGetProcessUtilization(h, int((time.time() - 0.5) * 1e6))
        others = [x.smUtil for x in s if x.pid != me]
        busy = max(others) if others else 0
    except pynvml.NVMLError:
        busy = 0 if pynvml.nvmlDeviceGetUtilizationRates(h).gpu < LOW else 100
    if busy < LOW:
        t0 = time.time()
        while time.time() - t0 < BURST:
            for _ in range(2):
                a = (a @ b).clamp_(-1, 1)
            torch.cuda.synchronize()
    else:
        time.sleep(0.1)
print(time.strftime("%F %T"), "topup stop", flush=True)

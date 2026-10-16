"""Idle-gap GPU burn for our own workspace allocation: BF16 matmul loop, stopped by SIGTERM.

Used only between real tasks (see workspace_loop.sh). It produces no research output and is
labelled `burn` in utilization.csv so it is never counted as experiment throughput.
"""
import signal
import time

import torch

running = True


def stop(*_):
    global running
    running = False


signal.signal(signal.SIGTERM, stop)
signal.signal(signal.SIGINT, stop)
n = 6144
a = torch.randn(n, n, device="cuda", dtype=torch.bfloat16)
b = torch.randn(n, n, device="cuda", dtype=torch.bfloat16)
print(time.strftime("%F %T"), "burn start", torch.cuda.get_device_name(0), flush=True)
while running:
    for _ in range(50):
        a = (a @ b).clamp_(-1, 1)
    torch.cuda.synchronize()
print(time.strftime("%F %T"), "burn stop", flush=True)

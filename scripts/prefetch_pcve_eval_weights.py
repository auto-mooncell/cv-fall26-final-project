"""Cache every weight the PCVE harness loads (CLIP, LPIPS, GroundingDINO) on the login node.

Compute nodes run with HF_HUB_OFFLINE=1, so the harness must find these in the project caches.
Constructing the harness's own PerceptualMetrics on CPU downloads exactly what it will ask for.
"""
import inspect
import sys

HARNESS = "/path/to/project/third_party/PCVE-RigidBench/eval"
sys.path.insert(0, HARNESS)
from metrics.perceptual import PerceptualMetrics  # noqa: E402

params = inspect.signature(PerceptualMetrics).parameters
kwargs = {"device": "cpu"} if "device" in params else {}
PerceptualMetrics(**kwargs)
print("PerceptualMetrics weights cached", sorted(params))

from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor  # noqa: E402

AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-tiny")
AutoModelForZeroShotObjectDetection.from_pretrained("IDEA-Research/grounding-dino-tiny")
print("GroundingDINO cached")

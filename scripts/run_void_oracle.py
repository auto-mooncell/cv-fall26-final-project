#!/usr/bin/env python3
"""Run VOID pass 1 and pass 2 on the P05 simulator case.

The pass-1 mask is the PCVE object mask rendered by this project, so this is
explicitly an upper-bound ``VOID + oracle masks`` run.  The old project's
environment and pinned CommonSource flow implementation are reused; only
outputs and reports are written under this project.
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "third_party/VOID"
MODEL = ROOT / "weights/CogVideoX-Fun-V1.5-5b-InP"
PASS1 = ROOT / "weights/VOID/void_pass1.safetensors"
PASS2 = ROOT / "weights/VOID/void_pass2.safetensors"
DATA = ROOT / "runs/gate0_void/input"
OUT = ROOT / "runs/gate0_void"
COMMON = Path("/path/to/causal-video-serial-depth-review/experiments/av_rl_coupling_20261005/latest_baselines_20261013/repos/common_source")
OLD_BIN = Path("/path/to/causal-video-serial-depth-review/experiments/av_rl_coupling_20261005/bin")


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def pass1() -> Path:
    import torch

    sys.path.insert(0, str(REPO))
    os.environ["PATH"] = str(OLD_BIN) + os.pathsep + os.environ.get("PATH", "")
    os.environ["HF_HUB_OFFLINE"] = "1"
    native = load_module("void_oracle_pass1", REPO / "inference/cogvideox_fun/predict_v2v.py")
    cm = load_module("void_oracle_config", REPO / "config/quadmask_cogvideox.py")
    cfg = cm.get_config()
    cfg.system.gpu_memory_mode = "model_full_load"
    cfg.video_model.model_name = str(MODEL)
    cfg.video_model.transformer_path = str(PASS1)
    cfg.data.data_rootdir = str(DATA)
    cfg.experiment.save_path = str(OUT / "pass1")
    cfg.experiment.skip_if_exists = False
    cfg.system.seed = 42
    report = {"complete": False, "method": "VOID + oracle masks", "case": "P05",
              "mask_source": "PCVE simulator oracle quadmask_0.mp4", "checkpoint_loads": []}
    report_path = OUT / "pass1_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)

    original = torch.nn.Module.load_state_dict

    def audited(module, state, *args, **kwargs):
        result = original(module, state, *args, **kwargs)
        if isinstance(module, native.CogVideoXTransformer3DModel):
            row = {"supplied_keys": len(state), "model_keys": len(module.state_dict()),
                   "missing": list(result.missing_keys), "unexpected": list(result.unexpected_keys)}
            report["checkpoint_loads"].append(row)
            report_path.write_text(json.dumps(report, indent=2) + "\n")
            if row["missing"] or row["unexpected"]:
                raise RuntimeError(f"incomplete pass-1 checkpoint load: {row}")
        return result

    torch.nn.Module.load_state_dict = audited
    started = time.monotonic()
    try:
        pipe, vae, generator = native.load_pipeline(cfg)
        native.run_inference(cfg, pipe, vae, generator, "P05", [-1])
        torch.cuda.synchronize()
        outputs = sorted((OUT / "pass1").glob("P05-fg=-1-*.mp4"))
        outputs = [p for p in outputs if "_tuple" not in p.name]
        if len(outputs) != 1:
            raise RuntimeError(f"expected one pass-1 video, got {outputs}")
        report.update({"complete": True, "seconds": time.monotonic() - started,
                       "output": str(outputs[0]), "sha256": sha(outputs[0])})
        report_path.write_text(json.dumps(report, indent=2) + "\n")
        return outputs[0]
    except BaseException as e:
        report.update({"error": repr(e), "seconds": time.monotonic() - started})
        report_path.write_text(json.dumps(report, indent=2) + "\n")
        raise
    finally:
        torch.nn.Module.load_state_dict = original


def pass2(pass1_video: Path) -> Path:
    import torch

    sys.path.insert(0, str(COMMON))
    sys.path.insert(0, str(REPO))
    os.environ["PATH"] = str(OLD_BIN) + os.pathsep + os.environ.get("PATH", "")
    os.environ["HF_HUB_OFFLINE"] = "1"
    flow_source = REPO / "inference/cogvideox_fun/make_warped_noise.py"
    tree = ast.parse(flow_source.read_text())
    retained = []
    removed = []
    for node in tree.body:
        call = node.value if isinstance(node, ast.Expr) else None
        if (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                and isinstance(call.func.value, ast.Name) and call.func.value.id == "rp"
                and call.func.attr in ("pip_import", "git_import")):
            removed.append(ast.unparse(node))
        elif isinstance(node, ast.Import) and any(x.name == "rp.git.CommonSource.noise_warp" for x in node.names):
            removed.append(ast.unparse(node))
        else:
            retained.append(node)
    if len(removed) != 3:
        raise RuntimeError(f"unexpected flow bootstrap ({len(removed)} removed)")
    tree.body = retained
    import noise_warp
    namespace = {"__name__": "void_pinned_flow", "nw": noise_warp}
    exec(compile(tree, str(flow_source), "exec"), namespace)

    native = load_module("void_oracle_pass2", REPO / "inference/cogvideox_fun/inference_with_pass1_warped_noise.py")
    cache = OUT / "warped_noise_cache"
    cache.mkdir(parents=True, exist_ok=True)
    destination = cache / pass1_video.stem
    if destination.exists():
        raise RuntimeError(f"refusing to overwrite {destination}")
    started = time.monotonic()
    report = {"complete": False, "method": "VOID + oracle masks", "case": "P05",
              "mask_source": "PCVE simulator oracle quadmask_0.mp4", "pass1": str(pass1_video),
              "checkpoint": str(PASS2), "flow_source": str(COMMON), "checkpoint_loads": []}
    report_path = OUT / "pass2_report.json"

    def generate(video_path, _cache_path):
        # The publisher's flow helper deliberately requires a fresh directory;
        # create only its parent and let the helper create the leaf.
        destination.parent.mkdir(parents=True, exist_ok=True)
        namespace["main"](str(video_path), str(destination))
        noise = destination / "noises.npy"
        if not noise.is_file():
            raise RuntimeError("flow helper did not create noises.npy")
        report["noise_sha256"] = sha(noise)
        return str(noise)

    native.generate_warped_noise_from_video = generate
    original = torch.nn.Module.load_state_dict

    def audited(module, state, *args, **kwargs):
        result = original(module, state, *args, **kwargs)
        if isinstance(module, native.CogVideoXTransformer3DModel):
            row = {"supplied_keys": len(state), "model_keys": len(module.state_dict()),
                   "missing": list(result.missing_keys), "unexpected": list(result.unexpected_keys)}
            report["checkpoint_loads"].append(row)
            report_path.write_text(json.dumps(report, indent=2) + "\n")
            if row["missing"] or row["unexpected"]:
                raise RuntimeError(f"incomplete pass-2 checkpoint load: {row}")
        return result

    torch.nn.Module.load_state_dict = audited
    try:
        sys.argv = [str(REPO / "inference/cogvideox_fun/inference_with_pass1_warped_noise.py"),
                    "--video_name", "P05", "--data_rootdir", str(DATA),
                    "--pass1_dir", str(pass1_video.parent), "--output_dir", str(OUT / "pass2"),
                    "--model_checkpoint", str(PASS2), "--model_name", str(MODEL),
                    "--warped_noise_cache_dir", str(cache), "--temporal_window_size", "85",
                    "--height", "384", "--width", "672", "--seed", "42",
                    "--guidance_scale", "6.0", "--num_inference_steps", "50", "--use_quadmask"]
        report["argv"] = sys.argv
        report_path.write_text(json.dumps(report, indent=2) + "\n")
        native.main()
        output = OUT / "pass2/P05_warped_noise_inference.mp4"
        if not output.exists() or output.stat().st_size == 0:
            raise RuntimeError(f"missing pass-2 output: {output}")
        report.update({"complete": True, "seconds": time.monotonic() - started,
                       "output": str(output), "sha256": sha(output)})
        report_path.write_text(json.dumps(report, indent=2) + "\n")
        return output
    except BaseException as e:
        report.update({"error": repr(e), "seconds": time.monotonic() - started})
        report_path.write_text(json.dumps(report, indent=2) + "\n")
        raise
    finally:
        torch.nn.Module.load_state_dict = original


def main() -> None:
    if not (PASS1.is_file() and PASS2.is_file() and MODEL.is_dir()):
        raise FileNotFoundError("VOID/CogVideoX weights are not staged")
    p1 = pass1()
    p2 = pass2(p1)
    (OUT / "summary.json").write_text(json.dumps({
        "method": "VOID + oracle masks", "case": "P05", "pass1": str(p1), "pass2": str(p2),
        "mask_is_oracle": True, "semantic_claim": "upper-bound mask condition only",
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()

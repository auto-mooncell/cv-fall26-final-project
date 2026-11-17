"""Round 130 (OpenVE vs Bernini): Bernini (r67 settings unchanged: v2v, 40 steps, every sampling
argument of its run_v2v.sh, single GPU, weights pinned on cuda:0) on the 50 OpenVE-Bench clips we judged (5 official
categories x 10). Input: our exported SRC.mp4 (the frames every other arm got) resampled to 81 evenly spaced frames at
16 fps (its sampler keeps all 81); prompt = the OpenVE instruction. Seed 42.
-> runs/r99/official/<vid>/BERNINI.mp4 (81 frames, 16 fps). Copies split by claims. Usage: venvs/bernini python r130.py"""
import json, os, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import r67_bernini as B  # noqa: E402

R = Path("/path/to/project")
OFF = R / "runs/r99/official"
IN = R / "runs/r130/in"


def read(p):
    import av
    with av.open(str(p)) as c:
        return np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)])


def main():
    items = json.load(open(R / "runs/r99/items.json"))
    vids = sorted(v for v in os.listdir(OFF) if (OFF / v / "SRC.mp4").exists())
    todo = [v for v in vids if not (OFF / v / "BERNINI.mp4").exists()]
    print("todo", len(todo), flush=True)
    if not todo:
        return
    IN.mkdir(parents=True, exist_ok=True)
    os.chdir(B.REPO)
    sys.path.insert(0, str(B.REPO))
    import argparse, torch
    from bernini.cli import add_common_args, build_pipeline, generation_kwargs, resolve_system_prompt, setup_logging
    setup_logging()

    def parse(s):
        p = argparse.ArgumentParser(); add_common_args(p)
        return p.parse_args(["--config", str(B.CFG), "--seed", str(s)] + B.V2V)
    from bernini.models import BerniniModel
    orig = BerniniModel.from_pretrained.__func__

    def to_gpu(cls, *a, **k):
        k.setdefault("torch_dtype", torch.bfloat16); k.setdefault("device_map", "cuda:0"); k.setdefault("low_cpu_mem_usage", True)
        return orig(cls, *a, **k)
    BerniniModel.from_pretrained = classmethod(to_gpu)

    def pin(m):
        if m is None:
            return
        base = torch.nn.Module.to

        def to(*a, **k):
            dev = k.get("device", a[0] if a and not isinstance(a[0], torch.dtype) else None)
            if dev is not None and str(dev) == "cpu":
                return m
            return base(m, *a, **k)
        m.to = to
    a0 = parse(42)
    torch.cuda.set_device(0)
    pipe = build_pipeline(a0, torch.device("cuda:0"))
    pipe.vae.to("cuda:0")
    mdl = pipe.model
    for m in (pipe.vae, mdl, mdl.mllm, getattr(mdl, "connector", None), getattr(mdl, "vit_decoder", None),
              getattr(mdl, "t5_text_encoder", None), mdl.diff_dec, getattr(mdl, "diff_dec_low", None),
              getattr(mdl.diff_dec, "transformer", None), getattr(mdl.diff_dec, "transformer_2", None)):
        pin(m)
    for v in todo:
        dst = OFF / v / "BERNINI.mp4"
        claim = Path(str(dst) + ".claim")
        if dst.exists():
            continue
        try:
            os.close(os.open(claim, os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            continue
        t0 = time.time()
        src = read(OFF / v / "SRC.mp4")
        vp = IN / f"{v}.mp4"
        if not vp.exists():
            B.write_mp4(str(vp) + ".tmp.mp4", src[np.round(np.linspace(0, len(src) - 1, 81)).astype(int)])
            os.rename(str(vp) + ".tmp.mp4", vp)
        a = parse(42)
        out = IN / f"{v}_out.mp4"
        prompt = items[v]["prompt"]
        pipe("v2v", prompt, video=str(vp), image=None, images=None, output_path=str(out),
             system_prompt=resolve_system_prompt({"task_type": "v2v"}, a), **generation_kwargs(a))
        os.replace(out, dst)
        claim.unlink(missing_ok=True)
        print(v, "bernini", f"{time.time() - t0:.0f} s", prompt[:80], flush=True)


if __name__ == "__main__":
    main()

"""Round 32 T3: T2 (oracle scene line, text only, A0 prompt) with gpt-oss-120b instead of Qwen3.5-27B, reasoning effort
medium, greedy. vLLM (venv vllm). Out runs/r31/pred/T3_H.json (raw outputs in runs/r32/t3_raw.json)."""
import json
import sys
from pathlib import Path

R = Path("/path/to/project")
sys.path.insert(0, str(R / "scripts"))
from r32_oracle import ORACLE  # noqa: E402

Q = ("Here is a description of the last 0.5 seconds of a video filmed by a fixed camera. Scene: {scene}\n"
     "Predict what will physically happen in the next 3.5 seconds. Write 1-2 plain sentences describing only the events: "
     "which objects move, where they go, what they hit, whether anything falls, tips over, bounces or stops, and where things "
     "end up. Use the object names from the scene. Do not describe the camera, the lighting or the image.")


def main():
    from vllm import LLM, SamplingParams
    hub = Path("/path/to/.huggingface/hub/models--openai--gpt-oss-120b/snapshots")
    path = str(next(hub.iterdir()))
    names = sorted(json.load(open(R / "runs/r31/pred/A0_H.json")))
    llm = LLM(path, gpu_memory_utilization=float(sys.argv[1]) if len(sys.argv) > 1 else 0.5, max_model_len=8192,
              enforce_eager=True)
    msgs = [[{"role": "user", "content": Q.format(scene=ORACLE[n[2:6]])}] for n in names]
    outs = llm.chat(msgs, SamplingParams(temperature=0, max_tokens=4000),
                    chat_template_kwargs={"reasoning_effort": "medium"})
    raw, pred = {}, {}
    for n, o in zip(names, outs):
        t = o.outputs[0].text
        raw[n] = t
        for sep in ("<|channel|>final<|message|>", "assistantfinal"):
            if sep in t:
                t = t.split(sep)[-1]
        pred[n] = t.replace("<|return|>", "").replace("<|end|>", "").strip()
    json.dump(raw, open(R / "runs/r32/t3_raw.json", "w"), indent=1)
    json.dump(pred, open(R / "runs/r31/pred/T3_H.json", "w"), indent=1)
    print("T3 done", len(pred))


if __name__ == "__main__":
    main()

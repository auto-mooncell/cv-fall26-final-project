"""OpenVE official judge (eval_openve_gemini.py: gemini-2.5-pro, system_instruction = the category rubric with the edit
prompt, contents = [source video, edited video], scores parsed by its check_format) on our blind-set exports:
official/<vid>/{SRC,K,OURS}.mp4. Vertex AI (project YOUR_PROJECT, ADC) instead of an API key; videos sent inline.
Sequential (429s at > 2 parallel calls). Resumable: results appended to scores.jsonl; usage logged for cost.
usage: python judge_official.py [--limit N]"""
import argparse, importlib.util, json, sys, time
from pathlib import Path
from google import genai
from google.genai import types

HERE = Path(__file__).parent
spec = importlib.util.spec_from_file_location("ove", HERE / "eval_openve_gemini.py")
ove = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ove)
MODEL = "gemini-3-flash-preview"  # official choice (eval_openve_gemini.py); 2.5-pro is not served to project YOUR_PROJECT

ap = argparse.ArgumentParser()
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()
client = genai.Client(vertexai=True, project="YOUR_PROJECT", location="global")
outf = HERE / "scores.jsonl"
done = set()
if outf.exists():
    for l in outf.read_text().splitlines():
        r = json.loads(l)
        done.add((r["vid"], r["arm"]))
todo = []
for d in sorted((HERE / "official").iterdir()):
    m = json.load(open(d / "meta.json"))
    for arm in ("K", "OURS"):
        if (m["vid"], arm) not in done:
            todo.append((d, m, arm))
if a.limit:
    todo = todo[: a.limit]
print("todo", len(todo), flush=True)
tin = tout = 0
for d, m, arm in todo:
    sys_prompt = ove.prompt_type[m["cat"]].format(edit_prompt=m["prompt"])
    parts = [types.Part.from_bytes(data=(d / "SRC.mp4").read_bytes(), mime_type="video/mp4"),
             types.Part.from_bytes(data=(d / f"{arm}.mp4").read_bytes(), mime_type="video/mp4")]
    rec = None
    for attempt in range(5):
        try:
            resp = client.models.generate_content(model=MODEL, contents=parts,
                                                  config=types.GenerateContentConfig(system_instruction=sys_prompt))
            u = resp.usage_metadata
            tin += u.prompt_token_count or 0
            tout += (u.candidates_token_count or 0) + (u.thoughts_token_count or 0)
            sc = ove.check_format(resp.text or "")
            if sc:
                rec = {"vid": m["vid"], "cat": m["cat"], "arm": arm, "scores": sc, "result": resp.text,
                       "tok_in": u.prompt_token_count, "tok_out": (u.candidates_token_count or 0) + (u.thoughts_token_count or 0)}
                break
            print("bad format", m["vid"], arm, flush=True)
        except Exception as e:
            print("err", m["vid"], arm, str(e)[:200], flush=True)
            time.sleep(10 * (attempt + 1))
    if rec:
        with open(outf, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(m["vid"], arm, rec["scores"], f"in {tin} out {tout} ~${tin * 0.5e-6 + tout * 3e-6:.2f}", flush=True)
print("done; tokens in", tin, "out", tout, f"~${tin * 0.5e-6 + tout * 3e-6:.2f} (gemini-3-flash list price)")

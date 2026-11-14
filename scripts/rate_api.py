"""Blind rater over the Claude API (one independent call per sheet, no memory between sheets).
Key: read from ~/.anthropic_api_key (chmod 600), never printed or logged.
Usage (venv vllm_q3vl, which has the anthropic SDK):
  python rate_api.py --sheets DIR --names "01_crop.jpg,01_full.jpg" --ids 01..22 --instr instr.txt --out labels.txt
--names is a template with NN replaced by each id; --instr is the rater instruction (the same text the raters
got), with {NN} replaced by the sheet id. Output: only the lines that start with the sheet id, appended per sheet."""
import argparse
import base64
import os
import re
import sys
import time
from pathlib import Path

import anthropic

MODEL = "claude-opus-5-5"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheets", required=True)
    ap.add_argument("--names", default="NN_crop.jpg,NN_full.jpg")
    ap.add_argument("--ids", required=True, help="comma list or a..b")
    ap.add_argument("--instr", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lines", type=int, default=3, help="expected label lines per sheet")
    ap.add_argument("--regex", default=r" [A-Z] [cws]", help="label line after the id")
    a = ap.parse_args()
    key = Path(os.path.expanduser("~/.anthropic_api_key")).read_text().strip()
    client = anthropic.Anthropic(api_key=key, max_retries=5)
    if ".." in a.ids:
        lo, hi = a.ids.split("..")
        ids = [f"{k:0{len(lo)}d}" for k in range(int(lo), int(hi) + 1)]
    else:
        ids = a.ids.split(",")
    instr = Path(a.instr).read_text()
    out = Path(a.out)
    done = {ln.split()[0] for ln in out.read_text().splitlines() if ln.strip()} if out.exists() else set()
    for nn in ids:
        if nn in done:
            continue
        content = []
        for name in a.names.split(","):
            p = Path(a.sheets) / name.replace("NN", nn)
            content.append({"type": "text", "text": p.name})
            content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                        "data": base64.standard_b64encode(p.read_bytes()).decode()}})
        content.append({"type": "text", "text": instr.replace("{NN}", nn)})
        for attempt in range(3):
            try:
                r = client.messages.create(model=MODEL, max_tokens=16000, thinking={"type": "adaptive"},
                                           messages=[{"role": "user", "content": content}])
            except anthropic.APIStatusError as e:
                print(nn, "API error", e.status_code, file=sys.stderr, flush=True)
                time.sleep(20)
                continue
            if r.stop_reason == "refusal":
                print(nn, "refusal", file=sys.stderr, flush=True)
                break
            text = "".join(b.text for b in r.content if b.type == "text")
            lines = [ln.strip() for ln in text.splitlines() if re.fullmatch(re.escape(nn) + a.regex, ln.strip())]
            if len(lines) >= a.lines:
                with open(out, "a") as f:
                    f.write("\n".join(lines[: max(a.lines, len(lines))]) + "\n")
                print(nn, "ok", len(lines), flush=True)
                break
            print(nn, "bad format, retry", flush=True)


if __name__ == "__main__":
    main()

"""Round 39b inputs (no GPU): end-to-end automatic arm PF. For every round-38 item (E1-E8 round-37 edits, N1-N9 minus
dropped N3): prompt = edited state line + the PFn text (neutral edit words + factual video), cleaned mechanically:
sentences mentioning 'original' are dropped and 'In the edited video,' is stripped. -> runs/r38/inputs_PF/<item>"""
import json
import os
import re
import sys
from pathlib import Path

R = Path("/path/to/project")
O = R / "runs/r38"
sys.path.insert(0, str(R / "scripts"))
import r38_run as RR  # noqa: E402


def clean(t):
    t = t.split("Prediction:")[-1].strip()
    sents = [s for s in re.split(r"(?<=[.!?])\s+", t) if s and "original" not in s.lower()]
    out = []
    for s in sents:
        s = re.sub(r"^In the edited video,\s*", "", s)
        out.append(s[:1].upper() + s[1:])
    return " ".join(out)


def main():
    pr = json.load(open(O / "pred.json"))
    log = {}
    for n, (ed, src, state, _) in RR.items().items():
        if n in RR.DROP:
            continue
        d = O / "inputs_PF" / n
        d.mkdir(parents=True, exist_ok=True)
        for f, p in (("none.mp4", ed), ("src.mp4", src)):
            if not (d / f).exists():
                os.symlink(Path(p).resolve(), d / f)
        txt = clean(pr[n]["PFn"])
        (d / "prompt.txt").write_text(state + " " + txt)
        json.dump({"pair": n, "t_e": 8, "frames": 96, "arm": "r39b PF", "src_item": n}, open(d / "meta.json", "w"))
        log[n] = txt
    json.dump(log, open(O / "pf_prompts_clean.json", "w"), indent=1)
    print("inputs_PF done", len(log))


if __name__ == "__main__":
    main()

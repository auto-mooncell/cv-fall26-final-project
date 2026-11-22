"""Round 149 R3 (pre-registered 2c591ba): Kiwi-Edit and VACE-14B given the consequence text, on the 37 set-R edits router v2
sends to the generator, seed 42, round-51 runners unchanged except the text:
  kiwi: instruction (r51_common.instruction) + " " + consequence sentence
  vace: state line replaced by the round-120 Z prompt (scene caption + consequence)
consequence sentence = round-120 Z prompt minus its S prompt (the caption). -> runs/r149/{kiwi,vace}/r69_<it>__s42.npz
Usage: python r149_base.py kiwi|vace|show"""
import json, runpy, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import r51_common as C  # noqa: E402

RUN = C.R / "runs"
C.O = RUN / "r149"
C.ROUNDS = {"r69": RUN / "r69/rm"}
C.SEEDS = (42,)


def routed():
    ct = json.load(open(RUN / "r128/contact_r69.json")); v1 = json.load(open(RUN / "r74/route_r69.json"))
    its = json.load(open(RUN / "r69/rm/items.json"))
    out = []
    for it in its:
        if its[it].get("dropped"):
            continue
        x = ct.get(it)
        if (x["d0.3"]["run"] >= 2) if x and x.get("key") else bool(v1[it]["hit"]):
            out.append(it)
    return set(out)


def texts(it):
    z = (RUN / "r120/inputs_Z" / it / "prompt.txt").read_text().strip()
    cp = json.load(open(RUN / "r69/rm/caption.json"))
    s = "A fixed camera films the following scene. " + cp.get(it, "").strip()
    sp = RUN / "r120/inputs_S" / it / "prompt.txt"
    if sp.exists():
        s = sp.read_text().strip()
    cons = z[len(s):].strip() if z.startswith(s) else z
    return z, cons


R = routed()
_items = C.items


def items():
    out = {}
    for k, v in _items().items():
        if v.get("dropped") or v["item"] not in R:
            continue
        z, cons = texts(v["item"])
        out[k] = dict(v, state=z, cons=cons)
    return out


C.items = items
_instr = C.instruction
C.instruction = lambda v: _instr(v) + " " + v.get("cons", "")

if __name__ == "__main__":
    m = sys.argv[1]
    if m == "show":
        for k, v in list(items().items())[:3]:
            print(k, "| KIWI:", C.instruction(v), "| VACE:", v["state"][-200:])
        print(len(items()))
        sys.exit(0)
    script = {"kiwi": "r51_kiwi.py", "vace": "r51_vace.py"}[m]
    sys.argv = [script]
    runpy.run_path(str(Path(__file__).parent / script), run_name="__main__")

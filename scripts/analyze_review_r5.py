import json, re
from collections import Counter
from math import sqrt
d = "/path/to/project/runs/review_r5/"
k = json.load(open(d + "key.json")); a = json.load(open(d + "review_r5_answers.json"))["answers"]
kind = {p["pair"]: p["intervention"] for p in json.load(open(d + "pairs.json"))}
def wilson(x, n, z=1.96):
    if not n: return (0, 0)
    p = x / n; c = (p + z * z / (2 * n)) / (1 + z * z / n); h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return round(c - h, 2), round(c + h, 2)
best, worst, ok, nb = Counter(), Counter(), Counter(), 0
for p, v in a.items():
    m = k[p]; note = v.get("note", "")
    b = m.get(v.get("best")); w = m.get(v.get("worst"))
    if b: best[b] += 1; nb += 1
    if w: worst[w] += 1
    acc = set(m[x] for x in re.findall(r"[ABCD]", note.split("，")[0]))  # letters in the first clause = 'about the same / fine' group
    for x in acc: ok[x] += 1
    print(f"{p:15s} {kind[p]:6s} best={b or '-':8s} worst={w or '-':8s} | " + re.sub(r"[ABCD]", lambda x: m[x.group(0)], note))
print("\nbest counts (n=%d):" % nb, {x: (c, wilson(c, nb)) for x, c in best.items()})
print("worst counts:", dict(worst))
print("named in the 'about the same / fine' group (first clause of the note):", dict(ok))
for kd in ("block", "post", "plank", "stroke"):
    bb = Counter(k[p].get(v.get("best")) for p, v in a.items() if kind[p] == kd and v.get("best"))
    print(kd, "best", dict(bb))

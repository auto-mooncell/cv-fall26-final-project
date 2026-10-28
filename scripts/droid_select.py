"""Round 22: pick DROID episodes whose instruction names a push / knock / roll-type action (free motion after contact)."""
import json, re, random, collections
from datetime import datetime
D = "/path/to/project/data/droid/meta/"
a = json.load(open(D + "aggregated-annotations-030724.json"))
man = json.load(open(D + "manifest.json"))
rel = {}
for m in man:
    p = m["path"].split("r2d2_full_raw/")[1].rsplit("/", 1)[0]  # LAB/success/DATE/FOLDER
    lab, _, _, folder = p.split("/")
    rel[(lab, folder)] = p
KW = re.compile(r"\b(push|pushes|knock|knocks|roll|rolls|topple|tip over|tip the|slide|slides|nudge|flick|bump|hit|hits|kick)\b", re.I)
OBJ = re.compile(r"\b(ball|cup|mug|can|bottle|box|block|cube|toy|car|marker|pen|apple|orange|fruit|bowl|plate|cylinder|duck|tape|sponge|glass|banana|lemon|carrot)s?\b", re.I)
NOT = re.compile(r"\b(tap|faucet|switch|button|drawer|door|lever|curtain|chair|lid|knob|handle|oven|microwave|toaster|cabinet|window|stool)s?\b", re.I)
hits, nomap = [], 0
for k, v in a.items():
    txt = " | ".join(x for x in v.values() if x)
    if not KW.search(txt) or not OBJ.search(txt) or NOT.search(txt):
        continue
    lab, _, ts = k.split("+")
    dt = datetime.strptime(ts, "%Y-%m-%d-%Hh-%Mm-%Ss")
    folder = dt.strftime("%a_%b_") + f"{dt.day:2d}".replace(" ", "_") + dt.strftime("_%H:%M:%S_%Y")
    p = rel.get((lab, folder))
    if p is None:
        nomap += 1
        continue
    hits.append({"key": k, "rel": p, "text": txt})
verbs = collections.Counter(KW.search(h["text"]).group(1).lower() for h in hits)
print("annotated", len(a), "keyword hits", len(hits), "unmapped", nomap, verbs.most_common())
random.seed(0); random.shuffle(hits)
json.dump(hits, open(D + "push_candidates.json", "w"), indent=0)
for h in hits[:25]:
    print(h["rel"], "::", h["text"][:110])

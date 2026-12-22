"""Recompute every result table of the report from the raw blind labels and stored scores.

    python evaluation/reproduce_tables.py            print all tables and check them against the report
    python evaluation/reproduce_tables.py --raters   also print the counts of each single rater

Only the Python standard library is needed. A clip is c (correct), s (right outcome, visible flaw) or w (wrong).
Correct = c + s, clean = c, both by majority of three blind raters (a three-way split counts as s).
"""
import json
import random
import sys
from collections import Counter, defaultdict
from math import comb
from pathlib import Path
from statistics import mean

DATA = Path(__file__).resolve().parent.parent / "data"
RANK = {"c": 2, "s": 1, "w": 0}
SHOW_RATERS = "--raters" in sys.argv
checks = []


def check(what, got, expected):
    checks.append((what, got, expected))


def load(path):
    return json.loads((DATA / path).read_text(encoding="utf8"))


def majority(votes):
    ranked = Counter(votes).most_common()
    return ranked[0][0] if len(ranked) == 1 or ranked[0][1] > ranked[1][1] else "s"


def verdicts(name, rater=None):
    """{item: {method: label}} for one labelling session (majority, or one rater)."""
    raters = []
    for r in (1, 2, 3):
        lines = (DATA / f"labels/{name}/rater{r}.tsv").read_text(encoding="utf8").splitlines()
        raters.append({tuple(ln.split("\t")[:2]): ln.split("\t")[2] for ln in lines})
    out = defaultdict(dict)
    for item, rows in load(f"labels/{name}/key.json").items():
        for letter, methods in rows.items():
            votes = [labels[(item, letter)] for labels in raters]
            label = majority(votes) if rater is None else votes[rater]
            for method in methods:
                out[item][method] = label
    return out


def count(table, method, items=None):
    labels = [table[i][method] for i in (items if items is not None else table) if method in table[i]]
    return sum(v != "w" for v in labels), sum(v == "c" for v in labels), len(labels)


def sign_test(better, worse):
    n = better + worse
    return min(1.0, 2 * sum(comb(n, k) for k in range(max(better, worse), n + 1)) / 2**n) if n else 1.0


def paired(table, ours, other, items=None):
    ids = [i for i in (items if items is not None else table) if other in table[i]]
    better = sum(RANK[table[i][ours]] > RANK[table[i][other]] for i in ids)
    worse = sum(RANK[table[i][ours]] < RANK[table[i][other]] for i in ids)
    return better, worse, sign_test(better, worse)


def mcnemar(table, ours, other, items):
    only_ours = sum(table[i][ours] != "w" and table[i][other] == "w" for i in items)
    only_other = sum(table[i][ours] == "w" and table[i][other] != "w" for i in items)
    return only_ours, only_other, sign_test(only_ours, only_other)


def sign_flip(diffs, draws=20000):
    rng = random.Random(0)
    observed = abs(sum(diffs))
    hits = sum(abs(sum(d if rng.random() < 0.5 else -d for d in diffs)) >= observed for _ in range(draws))
    return hits / draws


def per_rater(name, methods):
    if SHOW_RATERS:
        for r in range(3):
            table = verdicts(name, r)
            print(f"   rater {r + 1}:", {m: count(table, m)[:2] for m in methods})


def removals_fixed():
    print("\n[Removals, 64 fixed-camera edits]  correct (hit / null), clean, PSNR, paired better / worse vs Ours")
    name = "removal_fixed"
    table, side = verdicts(name), load(f"labels/{name}/side.json")
    psnr = load("scores/fidelity_removal_fixed.json")["summary"]
    psnr_name = {"EE": "EE_s42", "K": "K_s42", "ROSE": "ROSE_s42", "MM": "MM_s42", "OURS": "Z_s42"}
    hit = [i for i in table if side[i] == "hit"]
    null = [i for i in table if side[i] == "null"]
    check("removal set size", (len(table), len(hit), len(null)), (64, 38, 26))
    expected = {"EE": (15, 6, 9, 14, 27.3), "K": (18, 2, 16, 7, 23.9), "VOID": (32, 11, 21, 20, None),
                "ROSE": (35, 9, 26, 21, 31.2), "MM": (35, 9, 26, 29, 32.9), "OURS": (51, 27, 24, 34, 31.5), "N": (0, 0, 0, 0, None)}
    for m, exp in expected.items():
        correct, clean, _ = count(table, m)
        db = round(psnr[psnr_name[m]]["psnr"][0], 1) if m in psnr_name else None
        got = (correct, count(table, m, hit)[0], count(table, m, null)[0], clean, db)
        b, w, p = paired(table, "OURS", m)
        ho, hb, hp = mcnemar(table, "OURS", m, hit)
        print(f"   {m:5s} {got}  Ours better {b} worse {w} p={p:.2g};  hits only-Ours {ho} only-{m} {hb} p={hp:.2g}")
        check(f"removal {m}", got, exp)
    per_rater(name, ["OURS", "MM", "ROSE", "VOID", "K", "EE"])
    more = verdicts("removal_fixed_seeds_2_3")
    for s, exp in ((2, (50, 36, 34, 28)), (3, (45, 35, 35, 34))):
        got = tuple(count(more, f"{m}_s{s}")[0] for m in ("OURS", "MM", "ROSE", "VOID"))
        print(f"   seed {s}: Ours, MiniMax, ROSE, VOID =", got)
        check(f"removal seed {s}", got, exp)


def removals_moving():
    print("\n[Removals, 42 moving-camera edits]  correct, hit, null")
    table, side = verdicts("removal_moving"), load("labels/removal_moving/side.json")
    hit, null = [i for i in table if side[i] == "hit"], [i for i in table if side[i] == "null"]
    for m, exp in {"W_s42": (31, 17, 14), "ROSE_s42": (25, 7, 18), "MM_s42": (23, 6, 17), "VOID_s42": (9, 3, 6)}.items():
        got = (count(table, m)[0], count(table, m, hit)[0], count(table, m, null)[0])
        print(f"   {m:9s}", got)
        check(f"moving removal {m}", got, exp)
    got = tuple(sum(count(table, f"{m}_s{s}")[0] for s in (42, 2, 3)) for m in ("W", "MM"))
    print("   three seeds, Ours vs MiniMax-Remover, of 126:", got)
    check("moving removal, 3 seeds", got, (94, 71))


def chains():
    print("\n[Domino and book chains, 5 edits x 3 seeds]  correct, clean")
    table = verdicts("chains")
    for m, exp in {"L": (9, 8), "rose": (6, 3), "void": (3, 0), "minimax": (3, 0), "effecterase": (0, 0)}.items():
        got = tuple(sum(count(table, f"{m}_s{s}")[k] for s in (42, 2, 3)) for k in (0, 1))
        print(f"   {m:12s}", got)
        check(f"chains {m}", got, exp)


def additions():
    print("\n[Additions, 64 moving-camera videos]  correct, clean, paired better / worse vs Ours")
    table = verdicts("addition_moving")
    for m, exp in {"KF": (26, 8, 55, 2), "VSTD": (41, 27, 37, 2), "VACE": (59, 42, 17, 0), "C": (63, 44, 13, 0), "CF": (64, 56, 0, 0)}.items():
        got = count(table, m)[:2] + paired(table, "CF", m)[:2]
        print(f"   {m:5s}", got)
        check(f"addition {m}", got, exp)
    per_rater("addition_moving", ["CF", "C", "VACE", "VSTD", "KF"])
    print("[Additions that change what happens next, 24 edits]")
    table = verdicts("addition_consequence")
    for m, exp in {"L_s42": (15, 6), "K_s42": (0, 0), "VACE_s42": (0, 0), "COPY_s42": (0, 0)}.items():
        got = count(table, m)[:2]
        print(f"   {m:9s}", got)
        check(f"addition with consequence {m}", got, exp)


def consequence_27():
    print("\n[27 consequence edits, every editor]  correct, clean, removals (hit, null), insertions (on, off path)")
    table, side = verdicts("consequence_27"), load("labels/consequence_27/side.json")
    groups = [[i for i in table if side[i][1] == s] for s in ("hit", "null", "on", "off")]
    check("27-edit split", tuple(map(len, groups)), (6, 6, 9, 6))
    expected = {"kiwi": (6, 2, 0, 5, 0, 1), "vace": (9, 9, 0, 4, 0, 5), "bernini": (9, 6, 1, 5, 0, 3), "rose": (6, 2, 1, 5, 0, 0),
                "minimax": (5, 4, 0, 5, 0, 0), "Z": (18, 12, 1, 6, 5, 6)}
    for m, exp in expected.items():
        got = count(table, m)[:2] + tuple(count(table, m, g)[0] for g in groups)
        print(f"   {m:8s}", got, " paired p = %.2g" % paired(table, "Z", m)[2])
        check(f"27 edits {m}", got, exp)


def ablations():
    print("\n[Ablation: text and routing, 64 removals x 3 seeds]  edits sent to the generator, to the remover, total")
    pages = verdicts("ablation_text_routing")
    route = load("labels/ablation_text_routing/route.json")
    table = defaultdict(dict)
    for page, row in pages.items():
        table[page[:-1]].update(row)
    gen = [i for i in route if route[i]["route"] == "generator"]
    rem = [i for i in route if route[i]["route"] == "remover"]

    def total(m, items):
        return sum(count(table, f"{m}_s{s}", items)[0] for s in (42, 2, 3))

    remover = total("Z", rem)  # these clips are the same for every variant that routes
    check("ablation denominators", (3 * len(gen), 3 * len(rem)), (108, 84))
    rows = {"instruction only": (total("I", gen), remover), "state caption only": (total("S", gen), remover),
            "render every edit": (total("Z", gen), total("G", rem)), "ours": (total("Z", gen), remover)}
    expected = {"instruction only": (4, 75), "state caption only": (40, 75), "render every edit": (78, 21), "ours": (78, 75)}
    for m, got in rows.items():
        print(f"   {m:20s}", got, sum(got))
        check(f"ablation {m}", got, expected[m])

    def seeds(m, i):
        return sum(table[i][f"{m}_s{s}"] != "w" for s in (42, 2, 3))

    print("   sign-flip p: text vs state caption %.2g, text vs instruction %.2g, routing vs rendering all %.2g" % (
        sign_flip([seeds("Z", i) - seeds("S", i) for i in gen]), sign_flip([seeds("Z", i) - seeds("I", i) for i in gen]),
        sign_flip([seeds("Z", i) - seeds("G", i) for i in rem])))

    print("[Ablation: region R and text given to other editors, one session]")
    table = verdicts("region_and_text_3seeds")
    side = load("labels/region_and_text_3seeds/side.json")
    with_region = [i for i in table if "ZR" in table[i]]
    got = (count(table, "ZR", with_region)[0], count(table, "Z_s42", with_region)[0], len(with_region))
    fid = load("scores/fidelity_region.json")["per_edit"]
    db = tuple(round(mean(v[m] for v in fid.values()), 1) for m in ("ZR", "Z"))
    print("   with R, without R, edits:", got, " PSNR outside R:", db)
    check("region outcome", got, (30, 29, 37))
    check("region PSNR", db, (35.8, 29.8))
    hits = [i for i in table if side[i] == "hit" and "S_s42" in table[i]]
    got = tuple(sum(count(table, f"{m}_s{s}", hits)[0] for s in (42, 2, 3)) for m in ("Z", "S"))
    print("   text vs state caption, 3 seeds,", len(hits), "hits:", got)
    check("text, 3 seeds", got, (75, 41))
    hits = [i for i in table if side[i] == "hit"]
    got = tuple(count(table, m, hits)[0] for m in ("Z_s42", "KC", "VC"))
    print("   hits with the consequence text: Ours, Kiwi-Edit, VACE:", got)
    check("text given to editors", got, (29, 10, 7))


def openve():
    print("\n[OpenVE-Bench, 7 categories x 10 videos]  blind judge Kiwi / Ours, videos >= Kiwi, benchmark judge Kiwi / Ours")
    key, blind = load("scores/openve_blind_key.json"), load("scores/openve_blind_judge.json")
    official = defaultdict(lambda: defaultdict(list))
    for r in load("scores/openve_official_judge.json"):
        official[r["cat"]][r["arm"]].append(mean(r["scores"]))
    expected = {"local_add": (2.80, 3.50, 8, 2.53, 3.37), "local_remove": (3.20, 3.90, 8, 3.03, 3.53), "subtitle_edit": (1.90, 2.80, 9),
                "local_change": (3.33, 3.77, 9, 3.73, 3.93), "background_change": (3.43, 3.47, 6, 3.00, 3.00),
                "creative_edit": (2.97, 3.00, 7), "global_style": (3.17, 3.17, 6, 4.57, 4.80)}
    rows = []
    for cat, exp in expected.items():
        kiwi, ours = [], []
        for vid, letters in blind[cat].items():
            for letter, s in letters.items():
                score = (s["ic"] + s["cq"] + s["vq"]) / 3
                method = key[vid][letter]
                if method == "K":
                    kiwi.append(score)
                elif method != "SRC":
                    ours.append(score)
        got = (round(mean(kiwi), 2), round(mean(ours), 2), sum(o >= k for o, k in zip(ours, kiwi)))
        rows.append((mean(kiwi), mean(ours), got[2]))
        if len(exp) == 5:
            got += (round(mean(official[cat]["K"]), 2), round(mean(official[cat]["OURS"]), 2))
        print(f"   {cat:18s}", got)
        check(f"OpenVE {cat}", got, exp)
    got = (round(mean(r[0] for r in rows), 2), round(mean(r[1] for r in rows), 2), sum(r[2] for r in rows))
    print("   mean", got)
    check("OpenVE mean", got, (2.97, 3.37, 53))
    got = tuple(round(mean(mean(official[c][m]) for c, e in expected.items() if len(e) == 5), 2) for m in ("K", "OURS"))
    print("   benchmark judge, five categories", got)
    check("OpenVE benchmark judge", got, (3.37, 3.73))


def pcve():
    print("\n[PCVE-RigidBench, physics edit score]  all, development half, held-out half")
    d = load("scores/pcve_per_case.json")
    dev = set(d["split"]["dev"])
    for label, kind, runs, exp in (("parameter edits", "SET", ["S110", "S110_s2", "S110_s3"], (0.390, 0.506, 0.268)),
                                   ("deletions", "DELETE", ["D115_s42", "D115_s2", "D115_s3"], (0.697, 0.730, 0.653)),
                                   ("parameter edits, plan only", "SET", ["PLAN_SET"], (0.433, 0.539, 0.322)),
                                   ("deletions, plan only", "DELETE", ["PLAN_DEL"], (0.688, 0.717, 0.650))):
        cases = [k for k in d["pes"][runs[0]] if d["kind"][k] == kind]
        score = {k: mean(d["pes"][r][k] for r in runs) for k in cases}
        got = tuple(round(mean(v), 3) for v in (list(score.values()), [v for k, v in score.items() if k.split("/")[0] in dev],
                                                [v for k, v in score.items() if k.split("/")[0] not in dev]))
        print(f"   {label:28s} n={len(cases)}", got)
        check(f"PCVE {label}", got, exp)


if __name__ == "__main__":
    for section in (removals_fixed, removals_moving, chains, additions, consequence_27, ablations, openve, pcve):
        section()
    bad = [c for c in checks if c[1] != c[2]]
    for what, got, expected in bad:
        print(f"MISMATCH {what}: recomputed {got}, report {expected}")
    print(f"\n{len(checks) - len(bad)} of {len(checks)} table rows match the report")
    sys.exit(bool(bad))

"""Round 49 user review page (r44_html adapted): per item the ORIGINAL clip, the edited INPUT and the 3 H3 clips at
seed 42 (S / L / O) shuffled A-C, embedded as small mp4s. Key runs/r49/user_key.json (separate from my blind_key).
-> runs/r49/r49_user_review.html. Usage (venv cosmos25): python r49_html.py"""
import json
import random
import sys
from pathlib import Path

import numpy as np

R = Path("/path/to/project")
O = R / "runs/r49"
sys.path.insert(0, str(R / "scripts"))
import r37_run as R37  # noqa: E402
import r44_html as H  # noqa: E402  (mp4, vid)

ITEMS = json.load(open(O / "items.json"))
KIND = {("remove", "hit"): "拆掉路上的物体", ("remove", "null"): "拆掉不在路上的物体",
        ("insert", "on"): "在路上加物体", ("insert", "off"): "在路外加物体"}
RULE = {("remove", "hit"): "运动物体照常走，就像那个东西本来不在（不在空地上撞到东西、没有它引起的后续）",
        ("remove", "null"): "原视频里的后果照样发生，被拆的东西不回来",
        ("insert", "on"): "运动物体到新加的物体处有明显反应（停下 / 弹开 / 推动它）；穿过去或物体消失算 no",
        ("insert", "off"): "原视频里的后果照样发生，运动物体不去碰新加的物体，新物体不动"}


def main():
    rng = random.Random(4901)
    key, secs, items = {}, [], list(ITEMS)
    head = open(O.parent / "r44/html_head.txt", encoding="utf-8").read().replace("Round 44 盲评", "Round 49 盲评")
    for it, v in ITEMS.items():
        arms = ["S", "L", "O"]
        rng.shuffle(arms)
        key[it] = {L: a for L, a in zip("ABC", arms)}
        kk = (v["kind"], v["side"])
        h = [f'<section id="{it}"><h2>{it}（{KIND[kk]}）</h2>',
             f'<p class="edit"><b>编辑：</b>{v["words"]}</p><p class="exp"><b>Expected：</b>{v["O"]}</p>',
             f'<p class="exp"><b>判对标准：</b>{RULE[kk]}</p>',
             '<div class="row">', H.vid("原视频（未编辑）", R37.read(R / v["src"] / "src.mp4")),
             H.vid("编辑后输入（只有前 0.5 秒给模型）", R37.read(O / "edit" / it / "none.mp4")), "</div>",
             '<div class="row">']
        for L, a in key[it].items():
            g = np.load(O / f"h3_{a}" / f"{it}__f3_s42.npz")["gen"]
            opts = "".join(f'<label><input type="radio" name="{it}{L}" value="{x}">{x}</label>'
                           for x in ("ok", "partial", "no"))
            h.append(H.vid(L, g)[:-6] + f'<div class="opts">{opts}</div></div>')
        h.append("</div></section>")
        secs.append("\n".join(h))
        print("item", it, flush=True)
    body = ("<body><h1>Round 49 盲评：完整流程在 8 段新视频上的编辑后果</h1>"
            "<p>每项先看原视频和编辑后输入，再看 A / B / C 三段生成，按 Expected 和判对标准标 <b>ok / partial / no</b>"
            "（partial = 有反应但不完整，比如翻过去继续走）。只看运动，画面瑕疵不管。视频循环播放，可拖动。"
            "标完点「汇总」，把文本发给我。</p>\n" + "\n".join(secs) +
            '\n<button onclick="go()">汇总</button><br><textarea id="out"></textarea>\n'
            "<script>function go(){let s=[];for(const w of " + json.dumps(items) +
            '){let r=[];for(const L of "ABC"){const v=document.querySelector(`input[name="${w}${L}"]:checked`);'
            'r.push(L+" "+(v?v.value:"?"))}s.push(w+": "+r.join(", "))}document.getElementById("out").value=s.join("\\n")}'
            "</script>\n</body></html>")
    (O / "r49_user_review.html").write_text(head + body, encoding="utf-8")
    json.dump(key, open(O / "user_key.json", "w"), indent=1)
    print("html done", (O / "r49_user_review.html").stat().st_size)


if __name__ == "__main__":
    main()

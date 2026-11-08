"""Round 44 user review page: per item the ORIGINAL clip, the edited INPUT, and the 3 H3 clips at seed 42 (S / PF2 / O)
shuffled A-C, embedded as small mp4s (480x272, crf 30). Key runs/r44/user_key.json. -> runs/r44/r44_user_review.html
Usage (venv cosmos25): python r44_html.py HEAD_FILE"""
import base64
import io
import json
import random
import sys
from pathlib import Path

import av
import numpy as np
from PIL import Image

R = Path("/path/to/project")
O = R / "runs/r44"
sys.path.insert(0, str(R / "scripts"))
import r37_run as R37  # noqa: E402
import r44_run as R44  # noqa: E402

KIND = {"insert": "插入", "removal": "拆除", "null": "无影响"}


def mp4(v):
    buf = io.BytesIO()
    with av.open(buf, "w", format="mp4") as c:
        st = c.add_stream("libx264", rate=24)
        st.width, st.height, st.pix_fmt = 480, 272, "yuv420p"
        st.options = {"crf": "30", "preset": "slow"}
        for f in v:
            f = np.asarray(Image.fromarray(f).resize((480, 272), Image.BILINEAR))
            for pk in st.encode(av.VideoFrame.from_ndarray(f, format="rgb24")):
                c.mux(pk)
        for pk in st.encode():
            c.mux(pk)
    return "data:video/mp4;base64," + base64.b64encode(buf.getvalue()).decode()


def vid(cap, v):
    return (f'<div><div class="cap">{cap}</div><video width="420" controls loop muted playsinline '
            f'src="{mp4(v)}"></video></div>')


def main():
    rng = random.Random(4401)
    key, secs, items = {}, [], []
    for it, (kind, _, _, _, _, exp) in R44.ITEMS.items():
        if it in R44.DROP:
            continue
        items.append(it)
        arms = ["S", "PF2", "O"]
        rng.shuffle(arms)
        key[it] = {L: a for L, a in zip("ABC", arms)}
        words = R44.ITEMS[it][4]
        h = [f'<section id="{it}"><h2>{it}（{KIND[kind]}）</h2>',
             f'<p class="edit"><b>编辑：</b>{words}</p><p class="exp"><b>Expected：</b>{exp}</p>',
             '<div class="row">', vid("原视频（未编辑）", R37.read(O / "src" / it / "src.mp4")),
             vid("编辑后输入（只有前 0.5 秒给模型）", R37.read(O / "edit" / it / "none.mp4")), "</div>", '<div class="row">']
        for L, a in key[it].items():
            g = np.load(O / f"h3_{a}" / f"{it}__f3_s42.npz")["gen"]
            opts = "".join(f'<label><input type="radio" name="{it}{L}" value="{x}">{x}</label>'
                           for x in ("ok", "partial", "no"))
            h.append(vid(L, g)[:-6] + f'<div class="opts">{opts}</div></div>')
        h.append("</div></section>")
        secs.append("\n".join(h))
        print("item", it, flush=True)
    head = open(sys.argv[1], encoding="utf-8").read()
    body = ("<body><h1>Round 44 盲评：新数据集（PisaBench / Morpheus / IRIS）上的编辑后果</h1>"
            "<p>每项先看原视频和编辑后输入，再看 A / B / C 三段生成，对照 Expected 标 <b>ok / partial / no</b>。"
            "视频循环播放，可拖动。标完点「汇总」，把文本发给我。</p>\n" + "\n".join(secs) +
            '\n<button onclick="go()">汇总</button><br><textarea id="out"></textarea>\n'
            "<script>function go(){let s=[];for(const w of " + json.dumps(items) +
            '){let r=[];for(const L of "ABC"){const v=document.querySelector(`input[name="${w}${L}"]:checked`);'
            'r.push(L+" "+(v?v.value:"?"))}s.push(w+": "+r.join(", "))}document.getElementById("out").value=s.join("\n")}'
            "</script>\n</body></html>")
    (O / "r44_user_review.html").write_text(head + body, encoding="utf-8")
    json.dump(key, open(O / "user_key.json", "w"), indent=1)
    print("html done", (O / "r44_user_review.html").stat().st_size)


if __name__ == "__main__":
    main()

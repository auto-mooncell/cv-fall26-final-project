# Computer Vision (Fall 2026) final project: video editing

Code, data and labels for the Computer Vision (Fall 2026) final report
on editing real videos.

## 1. Recompute the tables (no GPU, about one second)

```
python evaluation/reproduce_tables.py
```

Python 3.9+ and nothing else. The script reads the raw labels of the three raters, takes the majority, and prints every result
table of the report with the paired tests. It ends with `58 of 58 table rows match the report`.
Add `--raters` to see the counts of each single rater.

| Report | Labels or scores |
| --- | --- |
| Tab. 2, removals | `data/labels/removal_fixed`, `removal_fixed_seeds_2_3`, `data/scores/fidelity_removal_fixed.json` |
| Sec. 5.1, moving camera | `data/labels/removal_moving` |
| Tab. 3, additions | `data/labels/addition_moving` |
| Sec. 5.2, additions with a consequence | `data/labels/addition_consequence` |
| Tab. 4, mixed set | `data/labels/consequence_27` |
| Tab. 5, ablations | `data/labels/ablation_text_routing`, `region_and_text_3seeds`, `data/scores/fidelity_region.json` |
| Sec. 5.6, OpenVE-Bench | `data/scores/openve_*.json` |
| Sec. 5.6, PCVE-RigidBench | `data/scores/pcve_per_case.json` |

Not covered by the script: the human check, the VOID project-page clips, the fine-tuning attempt and the Wan2.1-VACE scores.

**Label format.** `rater1.tsv` has one line per clip: edit, letter on the sheet, label. Labels are `c` (correct), `s` (right outcome
with a visible flaw) and `w` (wrong). `key.json` maps the letters to methods; raters never saw it. `side.json` says whether an edit
is a hit or a null edit. The instructions given to the raters are in `data/labels/rater_instructions_*.txt`.

Method names in the keys: `OURS`, `Z`, `W`, `CF`, `L` = our method; `ZR` = our method with region R pinned; `C`, `COPY` = paste only;
`S` = caption only; `I` = instruction only; `G` = generate every edit; `KC`, `VC` = Kiwi-Edit and VACE with our text;
`MM` = MiniMax-Remover; `EE` = EffectErase; `K` = Kiwi-Edit; `KF` = Kiwi-Edit with our edited frame; `VACE` = VACE (our tracked
mask on the additions); `VSTD` = VACE with one fixed mask; `N` = unedited source.

## 2. Run the method on a video

One GPU with about 100 GB of memory.

```
pip install -r requirements.txt        # and SAM 2.1 from its official repository
python -m video_edit.pipeline --src clip.mp4 --edit edit.json --out out/ --generator-transformer PATH [--moving-camera] [--pin start]
```

`PATH` is the `h3-base` folder of `OpenVDN/vdn-minimax-h3` on Hugging Face (the MiniMax H3 transformer in diffusers format). All other
models load by their default names. We tested with Python 3.12, PyTorch 2.9.1, transformers 5.22.1 and diffusers 0.42; older diffusers
versions lack the Qwen-Image-2.1 pipeline.

**`--pin`.** By default the generator keeps the frames up to the edit and everything outside the region R. `--pin start` keeps only the
frames up to the edit; this is the setting behind Tab. 2 and Tab. 5. R protects the background better, and on 37 edits both settings were
correct equally often (Sec. 5.5). Single clips can still differ: on the domino clip of Fig. 1, `--pin start` gave the right outcome,
while three renders with R each had an error, such as a second purple domino. Try another `--seed` or `--pin start` when that happens.

`clip.mp4` has 96 frames at 24 fps and the edit acts at frame 11. `edit.json`, with the box in 960 x 544 pixels:

```json
{"kind": "remove", "box": [540, 255, 750, 535],
 "instruction": "Remove the two books standing upright inside the red rectangle and show the floor there.",
 "edit_words": "removed the books standing on the right",
 "mover": "the falling box", "t_e": 11}
```

| File | Part of the method (Sec. 3) |
| --- | --- |
| `video_edit/edit.py` | the edit as pixels: edit the frame, carry it to every frame |
| `video_edit/region.py` | the affected region R |
| `video_edit/render.py` | pinned and free tokens in the frozen generator |
| `video_edit/consequence.py` | hit or null rule, and the consequence as text |
| `video_edit/track.py`, `hands.py` | tracking; hands in front of added objects |
| `video_edit/pipeline.py` | the three routes |
| `video_edit/remove.py` | null removals with MiniMax-Remover |

The output folder holds `edited.mp4`, `route.json` and, for a hit or an addition, `result.mp4`. For a null removal the pipeline writes
`remover_mask.npz` (the object's track plus the pixels the edit changed); then run

```
python -m video_edit.remove --src clip.mp4 --mask out/remover_mask.npz --out out/result.mp4 \
    --repo third_party/MiniMax-Remover --weights weights/minimax-remover
```

Models (all public): MiniMax H3, Qwen-Image-2.1, Qwen3.5-27B, Qwen3-VL-32B, SAM 2.1, Grounding DINO, SigLIP, MiniMax-Remover.

## 3. Repeat the experiments

**Source videos** are not included because of their licences. Download them from Physics-IQ, IRIS, Morpheus, PisaBench,
Perception Test, WISA-80K and OpenVE-Bench. `data/edits/*.json` lists every edit: object, box, moving object, instruction and expected
outcome. Place each 4-second window at the `src` path of its edit as `src.mp4`.

**Our method.** This writes one command per edit:

```
python -m video_edit.run_edit_list --edits data/edits/removal_fixed.json --videos VIDEO_DIR --out runs/removal_fixed --pin start
```

**Baselines.** `baselines/run_*.py` are the scripts we ran, one per method, with the settings of each method's own demo. They expect our
experiment folder layout (`runs/...`, `weights/...`, `third_party/...`) under `$PROJECT_ROOT`, and checkouts of ROSE, EffectErase
and Bernini under `$BASELINES_ROOT`. Read them mainly for the settings; paths need to be adapted.

**Scores.** `evaluation/make_blind_sheets.py` builds shuffled sheets from the result videos and
`evaluation/fidelity_outside_region.py` computes PSNR and LPIPS. `evaluation/run_pcve_benchmark.py` wraps the official
PCVE-RigidBench code.

## Limits of this repository

- The report's videos were made with our research scripts. `video_edit/` is a cleaned version of the same code, and
  `data/labels/removal_fixed` uses the earlier hit rule (`hit_from_object_track`) while the pipeline uses the track-based rule first.
  Single videos can therefore differ from those that were labelled.
- Raters are AI models. New labels will not match ours exactly, so compare methods only within one labelling session.

## Development history

`git log` on `main` includes the working history of the project code from 2026-10-16 to 2026-11-22 (433 commits); the working scripts
themselves are on the branch `development-history`. The package here was cleaned up from them in December.

"""Round 24: encode the H3 text prompts once (Qwen3-VL conditioner, hidden state 50, text-only presentation as in
h3_edit.py). Prompt per item = clip scene description + the item's own sentence + TAIL; null arm per clip = scene + TAIL.
Never states the outcome. Out: runs/r24/prompts/{key}.pt with prompt_embeds, text_token_tags, text.
Usage (venv sgr_vdn_h3): r24_prompts.py"""
import json
import sys
from pathlib import Path

import torch

VDN = Path("/path/to/visual-skill-lab/vendor/VDN-Minimax-H3")
sys.path.insert(0, str(VDN))
from diffusers.modular_pipelines.minimax_h3.encoders import get_qwen3vl_prompt_embeds  # noqa: E402
from diffusers.modular_pipelines.minimax_h3.modular_pipeline import MINIMAX_H3_TEXT_TAG  # noqa: E402
from transformers import AutoProcessor, AutoTokenizer, Qwen3VLForConditionalGeneration  # noqa: E402

sys.path.insert(0, "/path/to/project/scripts/h3")
import h3_edit as H  # noqa: E402

R = Path("/path/to/project/runs/r24")
TAIL = (" The camera does not move. Everything moves according to real-world physics; objects that touch each other "
        "react naturally. Realistic, sharp, natural lighting.")


def prompts():
    spec = json.load(open(R / "items.json"))
    out = {f"null__{c}": s + TAIL for c, s in spec["clips"].items()}
    for it in spec["items"]:
        out[it["id"]] = (it.get("scene") or spec["clips"][it["clip"]] + " " + it["h3"]) + TAIL  # delete / replace items carry their own scene text
    return out


def main():
    (R / "prompts").mkdir(parents=True, exist_ok=True)
    todo = {k: v for k, v in prompts().items() if not (R / "prompts" / f"{k}.pt").exists()}
    print("todo", len(todo), flush=True)
    if not todo:
        return
    te = Qwen3VLForConditionalGeneration.from_pretrained(H.UP, subfolder="text_encoder", torch_dtype=torch.bfloat16).to("cuda").eval()
    tok = AutoTokenizer.from_pretrained(H.UP, subfolder="tokenizer")
    proc = AutoProcessor.from_pretrained(H.UP, subfolder="processor")
    for k, text in todo.items():
        ids = tok(text, add_special_tokens=False)["input_ids"]
        with torch.no_grad():
            emb = get_qwen3vl_prompt_embeds(te, proc, ids, {}, text_encoder_layer=50, device="cuda", dtype=torch.bfloat16)
        torch.save({"prompt_embeds": emb[0].cpu(), "text_token_tags": torch.full((len(ids),), MINIMAX_H3_TEXT_TAG, dtype=torch.long),
                    "text": text}, R / "prompts" / f"{k}.pt")
        print(k, len(ids), flush=True)


if __name__ == "__main__":
    main()

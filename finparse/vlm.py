"""Shared helpers for building chat messages and running a vision model.

Used by train/sft.py (training examples, validation during training) and
eval/run_eval.py (zero-shot baselines, final evaluation). Heavy imports
(torch, PIL) happen inside functions so the scorer stays dependency-light.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from finparse.format import SYSTEM_PROMPT, USER_PROMPT, render_target

PATCH_PX = 32   # Qwen3-VL: 16 px patches merged 2x2, so one visual token per 32x32 px


def load_split(path: Path, limit: int | None = None) -> list[dict]:
    recs = [json.loads(l) for l in open(path) if l.strip()]
    return recs[:limit] if limit else recs


def estimate_tokens(rec: dict) -> int:
    """Rough sequence length: visual tokens + prompt + answer (about 3 chars/token)."""
    w, h = rec.get("width", 1280), rec.get("height", 800)
    visual = (w // PATCH_PX + 1) * (h // PATCH_PX + 1)
    return visual + 220 + len(render_target(rec)) // 3


def train_messages(rec: dict, img_root: Path, image_key: str = "train_image") -> dict:
    """One SFT example in the chat format UnslothVisionDataCollator expects.
    The image is a file path; the collator opens it lazily."""
    img = str(img_root / (rec.get(image_key) or rec["image"]))
    return {"messages": [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": [{"type": "image", "image": img},
                                     {"type": "text", "text": USER_PROMPT}]},
        {"role": "assistant", "content": [{"type": "text", "text": render_target(rec)}]},
    ]}


def generate(model, processor, image_path: str | Path, max_new_tokens: int = 1024) -> tuple[str, float, int]:
    """Greedy decode one table. Returns (text, seconds, new_tokens)."""
    import torch
    from PIL import Image

    image = Image.open(image_path).convert("RGB")
    messages = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": USER_PROMPT}]},
    ]
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(image, prompt, add_special_tokens=False, return_tensors="pt").to(model.device)
    t0 = time.time()
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)
    new = out[0, inputs["input_ids"].shape[1]:]
    text = processor.tokenizer.decode(new, skip_special_tokens=True) if hasattr(processor, "tokenizer") \
        else processor.decode(new, skip_special_tokens=True)
    return text, time.time() - t0, int(new.shape[0])


def evaluate(model, processor, records: list[dict], img_root: Path, image_key: str = "image",
             out_path: Path | None = None, max_new_tokens: int = 1024, log_every: int = 10) -> dict:
    """Generate for each record, score it, optionally save predictions (one JSON line each)."""
    from finparse.score import aggregate, score

    scores, fh = [], (open(out_path, "w") if out_path else None)
    t0 = time.time()
    for i, rec in enumerate(records, 1):
        text, secs, ntok = generate(model, processor, img_root / rec[image_key], max_new_tokens)
        s = score(text, rec)
        scores.append(s)
        if fh:
            fh.write(json.dumps({"id": rec["id"], "cik": rec["cik"], "image_key": image_key,
                                 "output": text, "seconds": secs, "new_tokens": ntok,
                                 "score": s.to_dict()}) + "\n")
            fh.flush()
        if i % log_every == 0 or i == len(records):
            a = aggregate(scores)
            print(f"  {i}/{len(records)}  fact_acc {a['fact_accuracy']:.3f}  f1 {a['f1']:.3f}  "
                  f"zero_err {a['zero_error_table_rate']:.3f}  {time.time() - t0:.0f}s", flush=True)
    if fh:
        fh.close()
    return aggregate(scores)

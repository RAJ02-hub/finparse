"""Final evaluation with vLLM: score one model on the test sets, fast.

Why vLLM: the training scripts generate one table at a time with Hugging Face
generate (about 30-90 s per table). vLLM batches all tables together with
continuous batching and PagedAttention, so a 1,707-table test set takes minutes.

Sets (any subset, comma separated):
  test      T1: clean rendered test tables        (test.jsonl, key "image")
  test_deg  T2: the same tables, degraded copies  (test.jsonl, key "image_degraded")
  val       validation, clean                     (val.jsonl)
  t3        T3: phone photos                      (t3.jsonl, images under the data folder)

    python eval/run_eval.py --model runs/sft1/merged --name sft --data D --img-root D/rendered --out runs/eval
    python eval/run_eval.py --model Qwen/Qwen3-VL-4B-Instruct --name base ...
    python eval/run_eval.py --model runs/sft1/merged --name sft_fp8 --quantization fp8 ...

Writes <out>/<name>/<set>.jsonl (one line per table: output + score incl. per-fact
correctness, used by eval/stats.py) and <out>/<name>/<set>_summary.json.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from finparse.format import SYSTEM_PROMPT, USER_PROMPT  # noqa: E402
from finparse.score import aggregate, score  # noqa: E402

SETS = {  # name -> (file, image key, image root is the data folder instead of --img-root)
    "test": ("test.jsonl", "image", False),
    "test_deg": ("test.jsonl", "image_degraded", False),
    "val": ("val.jsonl", "image", False),
    "t3": ("t3.jsonl", "image", True),
}


def data_url(path: Path) -> str:
    """Images go to vLLM inline as base64 data URLs (no local-file permissions needed)."""
    from PIL import Image

    im = Image.open(path).convert("RGB")
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def conversation(img: Path) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": data_url(img)}},
                                     {"type": "text", "text": USER_PROMPT}]},
    ]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="merged model folder or HF id")
    ap.add_argument("--name", required=True, help="system name used in output paths and tables")
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--img-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sets", default="test,test_deg")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--quantization", default=None, help="e.g. fp8 (weights quantized at load time)")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    a = ap.parse_args(argv)

    from vllm import LLM, SamplingParams

    llm = LLM(model=a.model, quantization=a.quantization, max_model_len=a.max_model_len,
              limit_mm_per_prompt={"image": 1}, gpu_memory_utilization=a.gpu_mem, seed=0)
    sp = SamplingParams(temperature=0.0, max_tokens=a.max_tokens)
    out_dir = a.out / a.name
    out_dir.mkdir(parents=True, exist_ok=True)

    for set_name in a.sets.split(","):
        fname, key, under_data = SETS[set_name]
        path = a.data / fname
        if not path.exists():
            print(f"skip {set_name}: {path} not found")
            continue
        recs = [json.loads(l) for l in open(path) if l.strip()][: a.limit]
        root = a.data if under_data else a.img_root
        convs = [conversation(root / r[key]) for r in recs]
        print(f"== {a.name} on {set_name}: {len(recs)} tables ==", flush=True)
        t0 = time.time()
        outs = llm.chat(convs, sp, use_tqdm=True)
        secs = time.time() - t0
        scores, n_tok = [], 0
        with open(out_dir / f"{set_name}.jsonl", "w") as fh:
            for r, o in zip(recs, outs):
                text = o.outputs[0].text
                n_tok += len(o.outputs[0].token_ids)
                s = score(text, r)
                scores.append(s)
                fh.write(json.dumps({"id": r["id"], "cik": r["cik"], "set": set_name, "system": a.name,
                                     "output": text, "score": s.to_dict()}) + "\n")
        res = aggregate(scores)
        res.update({"system": a.name, "set": set_name, "model": a.model, "quantization": a.quantization,
                    "seconds": secs, "pages_per_min": 60 * len(recs) / secs,
                    "output_tokens_per_s": n_tok / secs})
        print(json.dumps(res, indent=2), flush=True)
        (out_dir / f"{set_name}_summary.json").write_text(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

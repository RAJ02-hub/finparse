"""Frontier-model baseline: send the same table images and the same prompt to a hosted API model,
score the answers with the same scorer, and write them where eval/stats.py can compare them.

Why a subset: API calls cost money and are rate-limited, so we score a fixed, stratified sample
of the test set (default 200 tables, spread evenly over the 39 held-out companies, seed 0) plus
all 30 phone photos. Every system is compared with FinParse on exactly these tables (stats.py
pairs systems on the tables they share), so the comparison stays apples to apples.

What is held fixed: system prompt, user prompt, image bytes, scorer. What differs: the model.
The frontier models get no examples and no fine-tuning, the same as our zero-shot base model.

    export ANTHROPIC_API_KEY=...   # or OPENAI_API_KEY / GEMINI_API_KEY (never paste keys into chat or code)
    python eval/frontier.py --provider anthropic --model claude-opus-5-5 --name claude \
        --data ../data --img-root ../data/rendered --out ../runs/eval --sets test,t3

Re-running continues where it stopped: tables already answered are skipped.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import random
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from finparse.format import SYSTEM_PROMPT, USER_PROMPT  # noqa: E402
from finparse.score import aggregate, score  # noqa: E402

SETS = {"test": ("test.jsonl", "image", False), "test_deg": ("test.jsonl", "image_degraded", False),
        "val": ("val.jsonl", "image", False), "t3": ("t3.jsonl", "image", True)}


def png_bytes(path: Path) -> bytes:
    from PIL import Image
    buf = io.BytesIO()
    Image.open(path).convert("RGB").save(buf, format="PNG")
    return buf.getvalue()


def stratified(recs: list[dict], n: int, seed: int = 0) -> list[dict]:
    """Round-robin over companies so every held-out company contributes about n/39 tables."""
    rng = random.Random(seed)
    by = defaultdict(list)
    for r in recs:
        by[r["cik"]].append(r)
    for v in by.values():
        rng.shuffle(v)
    keys = sorted(by)
    out, i = [], 0
    while len(out) < n and any(by.values()):
        k = keys[i % len(keys)]
        if by[k]:
            out.append(by[k].pop())
        i += 1
    return out


def make_caller(provider: str, model: str, max_tokens: int):
    """Return f(png) -> text. One small adapter per provider; everything else is shared."""
    if provider == "anthropic":
        import anthropic
        client = anthropic.Anthropic()

        def call(png: bytes) -> str:
            resp = client.beta.messages.create(
                model=model, max_tokens=max_tokens, system=SYSTEM_PROMPT,
                betas=["server-side-fallback-2026-07-01"], fallbacks="default",  # re-route if a safety filter declines
                messages=[{"role": "user", "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                 "data": base64.standard_b64encode(png).decode()}},
                    {"type": "text", "text": USER_PROMPT}]}])
            if resp.stop_reason == "refusal":
                return ""
            return "".join(b.text for b in resp.content if b.type == "text")
        return call
    if provider == "openai":
        from openai import OpenAI
        client = OpenAI()

        def call(png: bytes) -> str:
            url = "data:image/png;base64," + base64.b64encode(png).decode()
            resp = client.responses.create(
                model=model, instructions=SYSTEM_PROMPT, max_output_tokens=max_tokens,
                input=[{"role": "user", "content": [{"type": "input_image", "image_url": url},
                                                    {"type": "input_text", "text": USER_PROMPT}]}])
            return resp.output_text or ""
        return call
    if provider == "gemini":
        from google import genai
        from google.genai import types
        client = genai.Client()

        def call(png: bytes) -> str:
            resp = client.models.generate_content(
                model=model,
                contents=[types.Part.from_bytes(data=png, mime_type="image/png"), USER_PROMPT],
                config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT, max_output_tokens=max_tokens))
            return resp.text or ""
        return call
    raise SystemExit(f"unknown provider {provider}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--provider", required=True, choices=["anthropic", "openai", "gemini"])
    ap.add_argument("--model", required=True, help="exact API model id; check the provider's model list")
    ap.add_argument("--name", required=True, help="system name in runs/eval and the results table")
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--img-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sets", default="test,t3")
    ap.add_argument("--n", type=int, default=200, help="tables per set (t3 always uses all 30)")
    ap.add_argument("--max-tokens", type=int, default=16000, help="room for reasoning models' thinking + answer")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--retries", type=int, default=4, help="attempts per table; 429s back off 60 s, 120 s, ...")
    ap.add_argument("--dry-run", action="store_true", help="print the subset size and 1 request, no API calls")
    a = ap.parse_args(argv)

    out_dir = a.out / a.name
    out_dir.mkdir(parents=True, exist_ok=True)
    call = None if a.dry_run else make_caller(a.provider, a.model, a.max_tokens)
    for set_name in a.sets.split(","):
        fname, key, under_data = SETS[set_name]
        recs = [json.loads(l) for l in open(a.data / fname) if l.strip()]
        if set_name != "t3":
            recs = stratified(recs, a.n)
        root = a.data if under_data else a.img_root
        path = out_dir / f"{set_name}.jsonl"
        if path.exists():  # drop failed calls (empty output) so a re-run retries them
            kept = [l for l in open(path) if l.strip() and json.loads(l)["output"]]
            path.write_text("".join(kept))
        done = {json.loads(l)["id"] for l in open(path)} if path.exists() else set()
        todo = [r for r in recs if r["id"] not in done]
        print(f"== {a.name} on {set_name}: {len(recs)} tables, {len(todo)} to do, "
              f"{len({r['cik'] for r in recs})} companies ==", flush=True)
        if a.dry_run:
            continue

        def one(r):
            t0 = time.time()
            for attempt in range(a.retries):
                try:
                    return r, call(png_bytes(root / r[key])), time.time() - t0
                except Exception as e:  # rate limits and transient errors: wait and retry
                    msg = str(e)
                    print(f"  {r['id']}: {type(e).__name__}: {msg[:160]} (attempt {attempt + 1})", flush=True)
                    if "per day" in msg.lower() or "PerDay" in msg:
                        break  # daily quota: retrying today will not help
                    time.sleep((60 if "429" in msg else 10) * (attempt + 1))
            return r, None, time.time() - t0  # failed: not written, so a re-run retries it

        with open(path, "a") as fh, ThreadPoolExecutor(a.concurrency) as pool:
            failed = 0
            for k, (r, text, secs) in enumerate(pool.map(one, todo), 1):
                if text is None:
                    failed += 1
                    continue
                s = score(text, r)
                fh.write(json.dumps({"id": r["id"], "cik": r["cik"], "set": set_name, "system": a.name,
                                     "model": a.model, "seconds": secs, "output": text,
                                     "score": s.to_dict()}) + "\n")
                fh.flush()
                if k % 20 == 0:
                    print(f"  {k}/{len(todo)}", flush=True)
        if failed:
            print(f"  {failed} tables failed (rate limit or error); run the same command again to retry them", flush=True)
        rows = [json.loads(l) for l in open(path)]
        rec_by = {r["id"]: r for r in recs}   # re-score saved outputs (same scorer, deterministic)
        res = aggregate([score(x["output"], rec_by[x["id"]]) for x in rows if x["id"] in rec_by])
        res.update({"system": a.name, "set": set_name, "model": a.model, "provider": a.provider,
                    "n_tables": len(rows), "empty_outputs": sum(1 for x in rows if not x["output"])})
        print(json.dumps(res, indent=2), flush=True)
        (out_dir / f"{set_name}_summary.json").write_text(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

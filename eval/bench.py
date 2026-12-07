"""Serving benchmark against a running vLLM OpenAI-compatible server.

Measures what a user of the service would feel: per-request latency (p50, p95)
and total throughput (pages per minute) at a given concurrency, plus cost per
1,000 pages from a GPU hourly price you pass in.

    vllm serve runs/sft1/merged --max-model-len 4096 --limit-mm-per-prompt '{"image":1}' &
    python eval/bench.py --url http://localhost:8000/v1 --model runs/sft1/merged \
        --data D --img-root D/rendered --n 200 --concurrency 16 --gpu-dollars-per-hour 2.0
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.run_eval import conversation  # noqa: E402


async def run(a) -> dict:
    from openai import AsyncOpenAI

    client = AsyncOpenAI(base_url=a.url, api_key="EMPTY")
    recs = [json.loads(l) for l in open(a.data / "test.jsonl") if l.strip()][: a.n]
    convs = [conversation(a.img_root / r["image"]) for r in recs]
    sem = asyncio.Semaphore(a.concurrency)
    lat, toks = [], []

    async def one(c):
        async with sem:
            t0 = time.perf_counter()
            r = await client.chat.completions.create(model=a.model, messages=c, temperature=0, max_tokens=1024)
            lat.append(time.perf_counter() - t0)
            toks.append(r.usage.completion_tokens)

    t0 = time.perf_counter()
    await asyncio.gather(*(one(c) for c in convs))
    wall = time.perf_counter() - t0
    lat.sort()
    ppm = 60 * len(convs) / wall
    res = {"model": a.model, "label": a.label, "n": len(convs), "concurrency": a.concurrency,
           "wall_s": wall, "pages_per_min": ppm,
           "p50_latency_s": lat[len(lat) // 2], "p95_latency_s": lat[int(0.95 * len(lat)) - 1],
           "output_tokens_per_s": sum(toks) / wall}
    if a.gpu_dollars_per_hour:
        res["usd_per_1000_pages"] = a.gpu_dollars_per_hour / (ppm * 60) * 1000
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://localhost:8000/v1")
    ap.add_argument("--model", required=True, help="the name the server was started with")
    ap.add_argument("--label", default="")
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--img-root", type=Path, required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--gpu-dollars-per-hour", type=float, default=None)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    res = asyncio.run(run(a))
    print(json.dumps(res, indent=2))
    if a.out:
        with open(a.out, "a") as fh:
            fh.write(json.dumps(res) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

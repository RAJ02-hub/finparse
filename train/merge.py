"""Merge a LoRA adapter into the base weights and save a 16-bit model folder for vLLM.

Why: vLLM serves a plain Hugging Face model folder fastest. (It can also apply
LoRA at request time, but not to the vision tower and with extra overhead.)
Merging = W_merged = W_base + B @ A for every adapted layer, written in BF16.

    python train/merge.py --adapter runs/sft1/adapter --out runs/sft1/merged
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    from unsloth import FastVisionModel

    model, processor = FastVisionModel.from_pretrained(str(a.adapter), load_in_4bit=True)
    # Unsloth fetches the 16-bit base weights and merges into those, not into the 4-bit copy.
    model.save_pretrained_merged(str(a.out), processor, save_method="merged_16bit")
    print("merged model written to", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

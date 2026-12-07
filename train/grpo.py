"""Stage 4b: GRPO on top of the SFT adapter, with the FinParse scorer as the reward.

Why GRPO here
  SFT copies the gold answers token by token, so every token counts the same.
  The scorer cares about different things: a wrong sign or a skipped row costs
  a fact, while different spacing costs nothing. GRPO optimizes the scorer
  directly: for each table image the model samples G answers, each answer is
  scored (reward = 0.9 * fact F1 + 0.1 * format), and answers that beat their
  group's average are made more likely. No value model and (with beta = 0) no
  reference model, so it fits on one GPU next to the 4-bit base.

What it does
  * loads the 4-bit base + the SFT LoRA adapter (trainable),
  * picks training tables where SFT still makes mistakes: 10-40 rows, degraded
    images (on short clean tables every sample scores 1.0 and GRPO learns nothing),
  * runs TRL's GRPOTrainer with finparse.score.grpo_reward,
  * saves the adapter and scores it on validation tables, same as sft.py.

Typical use (HPC: hpc/grpo.sbatch; Colab works too):
    python train/grpo.py --data D --img-root D/rendered --sft-adapter runs/sft1/adapter --out runs/grpo1 --max-steps 10   # smoke test
    python train/grpo.py --data D --img-root D/rendered --sft-adapter runs/sft1/adapter --out runs/grpo1                  # real run
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from finparse.format import SYSTEM_PROMPT, USER_PROMPT  # noqa: E402
from finparse.vlm import estimate_tokens, evaluate, load_split  # noqa: E402


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--img-root", type=Path, required=True)
    ap.add_argument("--sft-adapter", type=Path, required=True, help="adapter folder written by sft.py")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--min-rows", type=int, default=10, help="skip short tables: SFT already gets them all right")
    ap.add_argument("--max-rows", type=int, default=40, help="only tables with at most this many rows")
    ap.add_argument("--clean-too", action="store_true",
                    help="also use clean images (default: degraded only, where SFT still makes mistakes)")
    ap.add_argument("--max-prompt-tokens", type=int, default=2048, help="skip images with more visual tokens")
    ap.add_argument("--n-train", type=int, default=1200, help="training tables sampled (one pass at most)")
    ap.add_argument("--num-generations", type=int, default=6, help="G: answers sampled per table")
    ap.add_argument("--prompts-per-step", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--micro-batch", type=int, default=2, help="completions per forward/backward pass (memory)")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--beta", type=float, default=0.0, help="KL coefficient; 0 = no reference model")
    ap.add_argument("--max-steps", type=int, default=200)
    ap.add_argument("--save-steps", type=int, default=25)
    ap.add_argument("--vllm", action="store_true", help="sample with vLLM (needs vllm installed); faster")
    ap.add_argument("--eval-n", type=int, default=100)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=3407)
    return ap.parse_args(argv)


def n_rows(rec: dict) -> int:
    return len({f["row_idx"] for f in rec["facts"]})


def build_dataset(args):
    """HF Dataset with columns: prompt (chat), image (lazy-loaded file), record (JSON for the reward)."""
    from datasets import Dataset, Image

    train = load_split(args.data / "train.jsonl")
    # Smoke test lesson: on short clean tables all G samples score 1.0, the group has
    # zero variance, the advantage is 0 and nothing is learned. So train where the SFT
    # model still errs: longer tables, degraded images.
    def degraded(r):
        return r.get("train_image") and r["train_image"] != r["image"]
    pool = [r for r in train
            if args.min_rows <= n_rows(r) <= args.max_rows
            and (args.clean_too or degraded(r))
            and estimate_tokens(r) <= args.max_prompt_tokens + args.max_new_tokens]
    random.Random(args.seed).shuffle(pool)
    pool = pool[: args.n_train]
    print(f"GRPO pool: {len(pool)} tables ({args.min_rows}-{args.max_rows} rows, "
          f"{'all' if args.clean_too else 'degraded'} images) out of {len(train)}")
    prompt = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": USER_PROMPT}]},
    ]
    ds = Dataset.from_dict({
        "prompt": [prompt] * len(pool),
        # Mix clean and degraded images the same way SFT did.
        "image": [str(args.img_root / (r.get("train_image") or r["image"])) for r in pool],
        "record": [json.dumps(r) for r in pool],
    })
    return ds.cast_column("image", Image())


def make_config(args, cls, **kw):
    """Build GRPOConfig, dropping options this TRL version doesn't know (names moved between versions)."""
    names = {f.name for f in dataclasses.fields(cls)}
    dropped = sorted(k for k in kw if k not in names)
    if dropped:
        print("note: this TRL version has no option(s):", ", ".join(dropped))
    return cls(**{k: v for k, v in kw.items() if k in names})


def main(argv=None) -> int:
    args = parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "config.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=2))
    print("config:", json.dumps({k: str(v) for k, v in vars(args).items()}))

    import torch
    from unsloth import FastVisionModel  # before transformers/trl

    load_kw = dict(load_in_4bit=True, use_gradient_checkpointing="unsloth")
    if args.vllm:
        load_kw.update(fast_inference=True, gpu_memory_utilization=0.6, max_seq_length=4096)
    # Loading the adapter folder loads base + LoRA; we then make the LoRA weights trainable.
    model, processor = FastVisionModel.from_pretrained(str(args.sft_adapter), **load_kw)
    FastVisionModel.for_training(model)
    n_lora = 0
    for name, p in model.named_parameters():
        if "lora_" in name:
            p.requires_grad_(True)
            n_lora += p.numel()
    print(f"trainable LoRA params: {n_lora:,}")
    if n_lora == 0:
        raise SystemExit("no LoRA parameters found: is --sft-adapter the adapter folder from sft.py?")

    ds = build_dataset(args)

    from trl import GRPOConfig, GRPOTrainer

    from finparse.score import grpo_reward

    G = args.num_generations
    bf16 = torch.cuda.is_bf16_supported()
    cfg = make_config(
        args, GRPOConfig,
        output_dir=str(args.out / "checkpoints"),
        learning_rate=args.lr,
        adam_beta1=0.9, adam_beta2=0.99, weight_decay=0.1,
        warmup_steps=0.05, lr_scheduler_type="cosine",
        optim="adamw_8bit",
        bf16=bf16, fp16=not bf16,
        # TRL counts completions, not prompts: prompts_per_step * G completions per step,
        # processed micro_batch at a time (the smoke test peaked at 38.8 of 40 GB with 6).
        per_device_train_batch_size=args.micro_batch,
        gradient_accumulation_steps=args.prompts_per_step * G // args.micro_batch,
        num_generations=G,
        max_prompt_length=None,            # never cut image tokens out of the prompt
        max_completion_length=args.max_new_tokens,
        temperature=args.temperature,
        beta=args.beta,
        loss_type="dr_grpo",               # as in Unsloth's vision GRPO recipe
        importance_sampling_level="sequence",
        mask_truncated_completions=True,   # an answer cut off at the limit gets no gradient
        max_grad_norm=0.1,
        max_steps=args.max_steps,
        logging_steps=1,
        log_completions=False,
        save_steps=args.save_steps, save_total_limit=4,
        use_vllm=args.vllm,
        report_to="none",
        seed=args.seed,
        remove_unused_columns=False,       # keep the "record" column for the reward
    )
    trainer = GRPOTrainer(model=model, args=cfg, processing_class=processor,
                          reward_funcs=[grpo_reward], train_dataset=ds)

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    stats = trainer.train(resume_from_checkpoint=True if args.resume else None)
    secs = time.time() - t0
    steps = max(1, stats.global_step)
    hist = trainer.state.log_history
    rewards = [h["reward"] for h in hist if "reward" in h]
    run = {"train_seconds": secs, "steps": steps, "sec_per_step": secs / steps,
           "peak_mem_gb": torch.cuda.max_memory_reserved() / 2**30,
           "reward_first10": sum(rewards[:10]) / max(1, len(rewards[:10])),
           "reward_last10": sum(rewards[-10:]) / max(1, len(rewards[-10:])),
           # share of groups where all G answers scored the same (no learning signal)
           "frac_reward_zero_std": sum(h["frac_reward_zero_std"] for h in hist if "frac_reward_zero_std" in h)
                                   / max(1, sum(1 for h in hist if "frac_reward_zero_std" in h)),
           "gpu": torch.cuda.get_device_name(0)}
    print(json.dumps(run, indent=2))
    (args.out / "train_summary.json").write_text(json.dumps(run, indent=2))
    with open(args.out / "log_history.json", "w") as fh:
        json.dump(hist, fh)

    model.save_pretrained(str(args.out / "adapter"))
    processor.save_pretrained(str(args.out / "adapter"))
    print("adapter saved to", args.out / "adapter")

    if args.eval_n:
        FastVisionModel.for_inference(model)
        val = load_split(args.data / "val.jsonl")[: args.eval_n]
        print(f"== validation on {len(val)} tables (clean) ==")
        res = evaluate(model, processor, val, args.img_root, image_key="image",
                       out_path=args.out / "val_image.jsonl")
        print(json.dumps(res, indent=2))
        (args.out / "val_image_summary.json").write_text(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

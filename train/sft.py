"""Stage 4a: QLoRA supervised fine-tuning of Qwen3-VL-4B-Instruct on FinParse.

What it does
  * loads the 4-bit base model with Unsloth,
  * adds LoRA adapters (rank 16) to every linear layer of the LANGUAGE model;
    the vision tower stays frozen (it already sees fine, the job is reading
    numbers into the right format),
  * trains on (table image -> UNITS line + markdown table) pairs, with the
    loss masked to the answer tokens only (the model is not graded on
    reproducing the prompt),
  * saves the adapter, then scores it on validation tables with the same
    scorer used for evaluation and for the GRPO reward.

Typical use on Colab (see docs/colab.md):
    python train/sft.py --data {D} --img-root /content/rendered --out {D}/runs/sft1 --max-steps 10   # smoke test
    python train/sft.py --data {D} --img-root /content/rendered --out {D}/runs/sft1                  # 1 epoch
    python train/sft.py --data {D} --img-root /content/rendered --eval-only --out {D}/runs/base       # zero-shot base model
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from finparse.vlm import estimate_tokens, evaluate, load_split, train_messages  # noqa: E402

DEFAULT_MODEL = "unsloth/Qwen3-VL-4B-Instruct-unsloth-bnb-4bit"
QWEN_USER = "<|im_start|>user\n"
QWEN_ASSISTANT = "<|im_start|>assistant\n"


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="folder with train/val/test.jsonl")
    ap.add_argument("--img-root", type=Path, required=True, help="folder holding img/ and img_deg/")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--max-len", type=int, default=3072)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=None, help="LoRA scale numerator; default = rank (scale 1.0)")
    ap.add_argument("--no-4bit", action="store_true",
                    help="ablation: plain LoRA on a 16-bit base instead of QLoRA's 4-bit base")
    ap.add_argument("--vision", action="store_true",
                    help="ablation: also put LoRA adapters on the vision encoder (frozen by default)")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int, default=-1, help="overrides epochs when > 0")
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--limit-train", type=int, default=None)
    ap.add_argument("--clean-only", action="store_true", help="ablation: ignore augmented train images")
    ap.add_argument("--eval-n", type=int, default=50, help="validation tables scored after training")
    ap.add_argument("--eval-only", action="store_true", help="skip training: score the (base or --adapter) model")
    ap.add_argument("--adapter", type=Path, default=None, help="LoRA adapter to load for --eval-only")
    ap.add_argument("--resume", action="store_true", help="resume from the last checkpoint in --out")
    ap.add_argument("--seed", type=int, default=3407)
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "config.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=2))
    print("config:", json.dumps({k: str(v) for k, v in vars(args).items()}))

    import torch
    from unsloth import FastVisionModel  # import before transformers/trl, as Unsloth requires

    model, processor = FastVisionModel.from_pretrained(
        str(args.adapter) if (args.eval_only and args.adapter) else args.model,
        load_in_4bit=not args.no_4bit,     # QLoRA: frozen base stored as 4-bit NF4; LoRA: frozen base in BF16
        use_gradient_checkpointing="unsloth",
    )

    val = load_split(args.data / "val.jsonl")[: args.eval_n]

    if args.eval_only:
        FastVisionModel.for_inference(model)
        for key in ("image", "image_degraded"):
            print(f"== zero-shot / adapter eval on {len(val)} val tables ({key}) ==")
            res = evaluate(model, processor, val, args.img_root, image_key=key,
                           out_path=args.out / f"val_{key}.jsonl")
            print(json.dumps(res, indent=2))
            (args.out / f"val_{key}_summary.json").write_text(json.dumps(res, indent=2))
        return 0

    model = FastVisionModel.get_peft_model(
        model,
        finetune_vision_layers=args.vision,  # default False: vision tower frozen
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=args.lora_r, lora_alpha=args.lora_alpha or args.lora_r, lora_dropout=0.0, bias="none",
        random_state=args.seed,
    )
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"trainable params: {n_train:,} of {n_all:,} ({100 * n_train / n_all:.3f}%)  "
          f"[4-bit params are counted packed, so the total is understated]")

    # ---- data -------------------------------------------------------------
    train = load_split(args.data / "train.jsonl", args.limit_train)
    key = "image" if args.clean_only else "train_image"
    kept = [r for r in train if estimate_tokens(r) <= args.max_len]
    print(f"train tables: {len(train)}, kept {len(kept)} under ~{args.max_len} tokens "
          f"({len(train) - len(kept)} too long); image field: {key}")
    dataset = [train_messages(r, args.img_root, key) for r in kept]

    from trl import SFTConfig, SFTTrainer
    from unsloth.trainer import UnslothVisionDataCollator

    collator = UnslothVisionDataCollator(
        model, processor,
        resize="max",                       # images are already capped at 1,280 px; do not shrink digits
        train_on_responses_only=True,       # loss only on the assistant answer
        instruction_part=QWEN_USER,
        response_part=QWEN_ASSISTANT,
    )
    FastVisionModel.for_training(model)

    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    cfg = SFTConfig(
        output_dir=str(args.out / "checkpoints"),
        per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=0.03,  # transformers 5: a float < 1 here means a ratio of total steps
        weight_decay=0.01,
        optim="adamw_8bit",
        bf16=bf16, fp16=not bf16,
        logging_steps=5,
        save_steps=50, save_total_limit=3,
        seed=args.seed,
        report_to="none",
        max_length=args.max_len,
        # Required for vision SFT: the collator builds the batch from raw messages.
        remove_unused_columns=False,
        dataset_text_field="",
        dataset_kwargs={"skip_prepare_dataset": True},
    )
    trainer = SFTTrainer(model=model, processing_class=processor, data_collator=collator,
                         train_dataset=dataset, args=cfg)

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    stats = trainer.train(resume_from_checkpoint=True if args.resume else None)
    secs = time.time() - t0
    steps = max(1, stats.global_step)
    peak = torch.cuda.max_memory_reserved() / 2**30
    run = {"train_seconds": secs, "steps": steps, "sec_per_step": secs / steps,
           "peak_mem_gb": peak, "final_loss": stats.training_loss,
           "trainable_params": n_train, "examples": len(dataset),
           "gpu": torch.cuda.get_device_name(0)}
    print(json.dumps(run, indent=2))
    (args.out / "train_summary.json").write_text(json.dumps(run, indent=2))
    with open(args.out / "log_history.json", "w") as fh:
        json.dump(trainer.state.log_history, fh)

    model.save_pretrained(str(args.out / "adapter"))
    processor.save_pretrained(str(args.out / "adapter"))
    print("adapter saved to", args.out / "adapter")

    if args.eval_n:
        FastVisionModel.for_inference(model)
        print(f"== validation on {len(val)} tables (clean) ==")
        res = evaluate(model, processor, val, args.img_root, image_key="image",
                       out_path=args.out / "val_image.jsonl")
        print(json.dumps(res, indent=2))
        (args.out / "val_image_summary.json").write_text(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

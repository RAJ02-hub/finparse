D ?= data

.PHONY: help install test smoke crawl crawl-sample extract render split augment data sft grpo merge eval stats results demo

help:         ## list targets
	@grep -E '^[a-z-]+:.*## ' Makefile | sed 's/:.*## /\t/'

install:      ## core + tests
	pip install -e ".[dev]"

test:         ## all unit, integration and demo smoke tests
	python -m pytest -q

smoke:        ## demo smoke tests only (offline, no GPU)
	python -m pytest -q tests/test_demo_core.py

crawl:        ## needs EDGAR_IDENTITY="Your Name you@example.com"
	python data/crawl.py

crawl-sample:
	python data/crawl.py --max-companies 5

extract:
	python data/extract.py

render:       ## needs: playwright install chromium
	python data/render.py

split:
	python data/split.py --records data/rendered/rendered.jsonl

augment:
	python data/augment.py

data:         crawl extract render split augment   ## full data pipeline (CPU)

# GPU stages. On NYU HPC these run as Slurm jobs (see hpc/*.sbatch); D = data folder.
sft:          ## QLoRA SFT of Qwen3-VL-4B
	python train/sft.py --data $(D) --img-root $(D)/rendered --out runs/sft1

grpo:         ## GRPO on top of the SFT adapter
	python train/grpo.py --data $(D) --img-root $(D)/rendered --sft-adapter runs/sft1/adapter --out runs/grpo1

merge:        ## merge LoRA into BF16 weights for vLLM
	python train/merge.py --adapter runs/sft1/adapter --out runs/sft1/merged

eval:         ## score a merged model on the test sets with vLLM
	python eval/run_eval.py --model runs/sft1/merged --name sft --data $(D) --img-root $(D)/rendered --out runs/eval --sets test,test_deg

stats:        ## results table with cluster-bootstrap CIs and paired tests
	python eval/stats.py --runs runs/eval --systems base,sft --sets test,test_deg --compare sft:base --out runs/eval/results.md

results:      ## copy small result files from runs/ into results/ (after make stats)
	mkdir -p results/summaries results/configs
	-cp runs/eval/results.md runs/eval/ablations_val.md runs/eval/bench.jsonl results/
	-for d in runs/eval/*/; do [ -d "$$d" ] || continue; n=$$(basename $$d); mkdir -p results/summaries/$$n; cp $$d*_summary.json results/summaries/$$n/; done
	-for d in runs/*/; do [ -d "$$d" ] || continue; n=$$(basename $$d); [ -f $$d/config.json ] && mkdir -p results/configs/$$n && cp $$d/config.json results/configs/$$n/; done

demo:         ## offline demo from a cached example pack
	python demo/app.py --cache demo/sample_pack

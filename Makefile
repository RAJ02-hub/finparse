D ?= data

.PHONY: install test crawl crawl-sample extract render split augment data sft grpo merge eval stats demo

install:      ## core + tests
	pip install -e ".[dev]"

test:
	python -m pytest -q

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

demo:         ## offline demo from a cached example pack
	python demo/app.py --cache demo_cache

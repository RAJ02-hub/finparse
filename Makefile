.PHONY: install test crawl crawl-sample extract render split augment data-sample sft grpo serve bench eval reproduce demo

install:      ## core + tests
	pip install -e ".[dev]"

test:
	python -m pytest -q

# Stubs, filled in as each stage lands.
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

data-sample:  ; @echo "TODO: crawl-sample, extract, render, split, augment"
sft:          ; @echo "TODO (Raj): python train/sft.py --config train/configs/sft.yaml"
grpo:         ; @echo "TODO (Raj): python train/grpo.py --config train/configs/grpo.yaml"
serve:        ; @echo "TODO (Raj): bash serve/launch_vllm.sh"
bench:        ; @echo "TODO (Raj): python serve/bench.py"
eval:         ; @echo "TODO: python eval/run_eval.py"
reproduce:    ; @echo "TODO: python eval/make_tables.py  (tables + plots from results/predictions only)"
demo:         ; @echo "TODO (Harshaa): python app/app.py"

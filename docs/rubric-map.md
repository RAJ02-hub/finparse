# Course rubric map (CSCI-GA 3033-091 final project)

Where each graded item lives in this repository. Presentation and demo are graded live; repository and report are due **December 15, 2026**.

## GitHub repository (15%)

| Rubric item | Where |
| --- | --- |
| Organisation and readability: core logic, UI and evaluation separated | `finparse/` (core), `demo/` (UI), `eval/` (evaluation), `train/`, `data/`; [architecture](architecture.md) |
| Documentation and maintainability | module docstrings in every script, [contracts](contracts.md), [architecture](architecture.md) |
| Tests and error handling | `tests/` (57 tests: scorer, parser, extractor, renderer, split, augmentation, statistics, demo smoke tests, every CLI starts); CI in `.github/workflows/tests.yml` |
| Data and reproducibility | [`data/README.md`](../data/README.md), [reproducibility record](reproducibility.md), `.env.example`, `pyproject.toml` pins |
| Results and analysis: baselines, metrics, failure cases, runnable scripts | [`results/`](../results/), `eval/stats.py`, `eval/gallery.py`, `eval/row_errors.py` |
| Setup and launch | README quickstart, [tutorial](tutorial.md) Levels 1–2 |
| Use and troubleshooting | [tutorial](tutorial.md) (common problems), `make help` |
| No secrets committed | `.env.example` only; `.env` is git-ignored |

## Presentation (30%)

| Rubric item | Where / what to show |
| --- | --- |
| Problem domain, state of the art and limits | README "Why this exists" (sign, scale, period, row errors) and "Limitations"; compare TEDS-style metrics with the fact-level scorer |
| Why GenAI | README "The key idea": a VLM reads messy images; XBRL supplies free exact labels |
| Target users and use cases | RAG and agents over financial documents; the MCP tool (`query_table`) is the concrete use case |
| Research questions, hypotheses, scope | README "Research questions"; limits in "Limitations" (30 real photos, US filers, single seed) |
| Technical innovation | XBRL-as-labels pipeline, one scorer for metric and reward, GRPO with the evaluation reward |
| Architecture and integration | [architecture](architecture.md) |
| Performance, scalability, resource efficiency | README results and serving table (FP8, concurrency, $ per 1,000 pages) |
| User-experience improvements | Demo: cells coloured against the filing, source visibility; MCP citation |
| Quantitative metrics, baselines, significance, ablations | `results/headline_results.md`, `eval/stats.py` (cluster bootstrap, McNemar), `hpc/ablate.sbatch` |
| Case studies, error analysis, limitations | `eval/gallery.py`, `eval/row_errors.py` (115 of 118 photo row errors are row shifts) |

## Demo (30%)

| Rubric item | Where |
| --- | --- |
| Working end-to-end functionality (live preferred) | `demo/app.py` live tab against vLLM; offline pack from `demo/make_cache.py` as backup (label it as recorded outputs) |
| Backup recording | Record a screen capture of the live tab before the slot |
| Simplicity and reliability | One command to launch; an unreachable model server or a bad example shows a message on the page instead of crashing (`demo/app.py`) |
| Responsive UX, latency claims backed by measurements | `eval/bench.py`, serving table in the README |

Suggested two-minute demo: pick one table where the base model drops a minus sign or shifts a row, show both outputs side by side, then ask the MCP tool for one cell and show its citation.

## Report (15%) and proposal alignment

| Rubric item | Where |
| --- | --- |
| Methodology: setup, data, model, training | [reproducibility](reproducibility.md), [data README](../data/README.md), [architecture](architecture.md) |
| Results and analysis | `results/`, README "What we found" |
| Related work and critical analysis | not in the repo: write in the report (TEDS and edit-distance metrics, table-structure models, OCR pipelines, general VLMs, frontier APIs) |
| Alignment with the revised proposal and TA feedback | [ta-feedback](ta-feedback.md) (fill in) |

## Still open before submission

These need information only the team has:

1. Fill in [`ta-feedback.md`](ta-feedback.md).
2. Run `make results` on the cluster and commit the files it copies into `results/` (the headline numbers are already there, the full intervals, ablations, benchmark file and per-run configs are not).
3. Run `eval/gallery.py` and commit a few failure examples for the report.
4. Decide on a licence file (none is included).
5. Optional baselines the README lists as missing: a frontier model (`eval/frontier.py`) and an OCR pipeline.

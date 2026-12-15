# Architecture

## System at a glance

```mermaid
flowchart TB
    subgraph Offline["Offline: build data and train (CPU, then 1 GPU)"]
        EDGAR[SEC EDGAR 10-K, inline XBRL] --> EX[extract.py<br/>facts = value, year, row, scale]
        EDGAR --> RN[render.py<br/>Chromium crop of each table]
        EX --> SP[split.py by company]
        RN --> SP --> AG[augment.py<br/>scan / photo noise]
        AG --> SFT[sft.py<br/>QLoRA on Qwen3-VL-4B]
        SFT --> GRPO[grpo.py<br/>reward = scorer]
        GRPO --> MG[merge.py<br/>LoRA into BF16]
    end
    subgraph Serve["Serving and evaluation (1 GPU, vLLM)"]
        MG --> V[vLLM server<br/>BF16 or FP8]
        V --> EV[run_eval.py + stats.py]
        V --> APP[demo/app.py Gradio]
        V --> MCP[demo/mcp_server.py<br/>parse_table, query_table]
    end
    SC((finparse/score.py)) -.reward.-> GRPO
    SC -.metric.-> EV
    SC -.colouring.-> APP
```

## Components

| Component | Responsibility | Why this design |
| --- | --- | --- |
| `finparse/format.py` | The prompt, the gold-answer renderer (`render_target`) and a tolerant parser for model output | One contract for every system, so base models, frontier APIs and FinParse are compared on identical terms. |
| `finparse/score.py` | Fact-level scorer: row match, year, exact value after sign and scale; classifies each miss | The same function is the evaluation metric and the GRPO reward, so we optimise what we report. F1 (not recall) stops the model gaming the reward by repeating numbers. |
| `data/*` | Crawl, label, render, split, augment | XBRL gives a free exact label for every number, which removes manual annotation. Splitting by company prevents leakage. |
| `train/sft.py` | QLoRA on the language layers only, loss on answer tokens only | The vision tower already sees the pixels; the job is writing numbers in the right format. 33M trainable parameters fit one A100 40GB. |
| `train/grpo.py` | GRPO with `grpo_reward`, no value model, no reference model (beta = 0), degraded long tables only | Short clean tables give every sample the same reward and no learning signal, so the pool is restricted to tables where SFT still errs. |
| `eval/run_eval.py`, `stats.py` | vLLM batch evaluation, cluster-bootstrap CIs, paired tests | Tables of one company share a layout, so bootstrapping over companies avoids overstating certainty. |
| `eval/bench.py` | Latency, throughput and cost per 1,000 pages against a live server | Shows the cost side of the trade-off (BF16 vs FP8, 1 vs 16 concurrent requests). |
| `demo/` | Gradio comparison app and an MCP server sharing `demo/core.py` | The app shows the evidence (cells coloured against the SEC filing); the MCP tool shows integration with an agent. |

## Data flow for one table

1. `render.py` screenshots the table with its heading, so the image contains the units line, the year header and the rows.
2. The image and `USER_PROMPT` go to Qwen3-VL. The model answers with `UNITS: ...` and a markdown table (Contract 2).
3. `parse_output` turns the text into cells `(row, year, value)` plus a scale.
4. `score` matches each gold fact to at most one cell and labels every miss `sign`, `scale`, `period`, `row`, `digit` or `missing`.
5. The same cells feed the reward (training), the metrics (evaluation) or the coloured table (demo).

## Design trade-offs

- **Exact-match scoring** is harsh (one wrong `UNITS` word zeroes a table) but matches how finance users experience errors. Error types make the harshness diagnosable.
- **LoRA on language layers only** is cheaper and was the default; adding vision adapters or using a 16-bit base are available as ablations (`hpc/ablate.sbatch`, scored on validation data).
- **FP8 weights at load time** raise throughput with no measured accuracy loss; the cost is a dependency on a GPU with FP8 support.
- **XBRL is a training signal, not a runtime input.** The product target is documents without tags (scans, photos, decks).

## Where to look for failures

`eval/gallery.py` and `eval/row_errors.py` build the error gallery and the row-shift analysis. Failure modes found so far are listed under "What we found" in the README.

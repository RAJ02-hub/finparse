"""FinParse demo: table image in, structured table out, checked against the SEC's numbers.

Two ways to run it:
  * offline (works anywhere, no GPU): examples from demo/make_cache.py
        python demo/app.py --cache demo/sample_pack     (ships with the repo)
  * live: also parse new uploads with vLLM servers running FinParse (and optionally the base model)
        python demo/app.py --cache demo_cache --ours-url http://localhost:8000/v1 --ours-model runs/grpo1/merged \
                           [--base-url http://localhost:8001/v1 --base-model Qwen/Qwen3-VL-4B-Instruct]

Colors: green = cell matches the XBRL value the company filed with the SEC,
red = wrong value, grey = a cell the gold table does not have.
"""

from __future__ import annotations

import argparse
import html
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from demo.core import call_model, table_html  # noqa: E402

KIND = {"win": "base model wrong, FinParse right", "both": "both right", "fail": "FinParse still wrong"}


def summary(m: dict | None) -> str:
    if not m:
        return ""
    errs = ", ".join(f"{k} {v}" for k, v in m["errors"].items() if v) or "none"
    flag = "✅ every number right" if m["zero_error"] else "❌ has errors"
    return f"<p><b>{m['tp']}/{m['n_gold']}</b> numbers right ({100 * m['fact_accuracy']:.0f}%) · {flag} · errors: {errs}</p>"


def build(a):
    import gradio as gr
    from PIL import Image

    examples = [json.loads(l) for l in open(a.cache / "examples.jsonl")] if a.cache else []
    labels = [f"{i + 1}. {e['company']} ({KIND.get(e['kind'], e['kind'])})" for i, e in enumerate(examples)]

    def show(label):
        try:
            return _show(label)
        except Exception as ex:          # show the reason on the page instead of a bare "Error"
            import traceback
            traceback.print_exc()
            msg = f"<pre>{type(ex).__name__}: {ex}</pre>"
            return None, msg, msg

    def _show(label):
        e = examples[labels.index(label)]
        cols = []
        for name, text in e["outputs"].items():
            h, m = table_html(text, e["record"])
            cols.append(f"<h3>{name}</h3>{summary(m)}{h}")
        return Image.open(a.cache / e["image"]).convert("RGB"), cols[0], cols[1]   # PIL, not a path: Gradio refuses paths outside its folder

    def live(img):
        if img is None:
            return "Upload an image first.", ""
        outs = []
        for name, url, model in (("FinParse", a.ours_url, a.ours_model), ("Base Qwen3-VL-4B", a.base_url, a.base_model)):
            if not url:
                outs.append(f"<h3>{name}</h3><p>(no server configured)</p>")
                continue
            t0 = time.time()
            try:
                text = call_model(img, url, model, timeout=60)
            except ImportError as ex:    # demo extras not installed
                outs.append(f"<h3>{name}</h3><p style='color:#b00'>Missing package ({html.escape(str(ex))}). "
                            "Install the demo extras: pip install -e \".[demo]\"</p>")
                continue
            except Exception as ex:      # server down, wrong model name, timeout: say so on the page
                outs.append(f"<h3>{name}</h3><p style='color:#b00'>Could not reach the model server at "
                            f"{html.escape(url)}: {html.escape(type(ex).__name__)}. Is vLLM running?</p>")
                continue
            h, _ = table_html(text)
            outs.append(f"<h3>{name}</h3><p>{time.time() - t0:.1f} s</p>{h}")
        return outs[0], outs[1]

    with gr.Blocks(title="FinParse") as ui:
        gr.Markdown("# FinParse: reading financial tables, graded by the SEC\n"
                    "Green = matches the XBRL value filed with the SEC · red = wrong · grey = not in the filing's table")
        if examples:
            with gr.Tab("Test-set examples"):
                pick = gr.Dropdown(labels, value=labels[0], label="Example (held-out company)")
                img = gr.Image(type="pil", label="Input image", height=420)
                with gr.Row():
                    left, right = gr.HTML(), gr.HTML()
                pick.change(show, pick, [img, right, left])
                ui.load(show, pick, [img, right, left])
        with gr.Tab("Try your own"):
            up = gr.Image(type="pil", label="Upload a table screenshot or photo")
            go = gr.Button("Parse")
            with gr.Row():
                o1, o2 = gr.HTML(), gr.HTML()
            go.click(live, up, [o1, o2])
    return ui


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, default=None)
    ap.add_argument("--ours-url"); ap.add_argument("--ours-model")
    ap.add_argument("--base-url"); ap.add_argument("--base-model")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true", help="public gradio.live link (handy on the cluster)")
    a = ap.parse_args(argv)
    if a.cache:
        a.cache = a.cache.resolve()
    build(a).launch(server_port=a.port, share=a.share,
                    allowed_paths=[str(a.cache)] if a.cache else None)
    return 0


if __name__ == "__main__":
    sys.exit(main())

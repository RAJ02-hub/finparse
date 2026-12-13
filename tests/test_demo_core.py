"""Demo smoke tests: everything the Gradio app and the MCP server do with a model answer,
run offline on the sample fixture (no GPU, no server, no gradio/mcp install needed)."""

import subprocess
import sys
from pathlib import Path

from demo.core import image_to_data_url, lookup, table_html, to_structured

ROOT = Path(__file__).resolve().parents[1]


def test_to_structured_units_scale_and_rows(sample_output):
    t = to_structured(sample_output)
    assert t["units"] == "millions" and t["scale"] == 10 ** 6
    assert [r["label"] for r in t["rows"]][-1] == "Other income/(expense), net"
    assert t["rows"][0]["values"] == {"2025": 307003.0, "2024": 294866.0, "2023": 298085.0}


def test_lookup_applies_scale_and_cites_the_cell(sample_output):
    t = to_structured(sample_output)
    r = lookup(t, "total net sales", 2024)
    assert r["value"] == 391035 * 10 ** 6 and r["as_printed"] == 391035
    assert r["citation"]["row"] == "Total net sales" and r["citation"]["year"] == 2024


def test_lookup_keeps_the_sign_of_negative_values(sample_output):
    assert lookup(to_structured(sample_output), "Other income/(expense), net", 2023)["value"] == -565 * 10 ** 6


def test_lookup_reports_missing_year_and_empty_table(sample_output):
    r = lookup(to_structured(sample_output), "Services", 1999)
    assert "error" in r and set(r["available_years"]) == {"2025", "2024", "2023"}
    assert "error" in lookup(to_structured("not a table"), "Services", 2025)


def test_table_html_marks_every_cell_green_for_a_perfect_answer(sample_record, sample_output):
    html, m = table_html(sample_output, sample_record)
    assert m["tp"] == m["n_gold"] == 12 and m["zero_error"]
    assert html.count("#d6f5d6") == 12 and "#ffd6d6" not in html


def test_table_html_marks_a_sign_error_red_and_counts_it(sample_record, sample_output):
    wrong = sample_output.replace("-321", "321")
    html, m = table_html(wrong, sample_record)
    assert not m["zero_error"] and m["errors"]["sign"] == 1
    assert html.count("#ffd6d6") == 1


def test_table_html_lists_missed_rows(sample_record, sample_output):
    dropped = "\n".join(l for l in sample_output.splitlines() if "Services" not in l)
    html, m = table_html(dropped, sample_record)
    assert m["errors"]["missing"] == 3 and "Missed" in html and "Services 2025" in html


def test_table_html_without_gold_does_not_color(sample_output):
    html, m = table_html(sample_output)
    assert m is None and "#d6f5d6" not in html


def test_table_html_escapes_model_text():
    html, _ = table_html("UNITS: millions\n| Line item | 2025 |\n| <script>x</script> | 1 |")
    assert "<script>" not in html


def test_image_to_data_url_round_trip():
    from PIL import Image

    url = image_to_data_url(Image.new("RGB", (4, 4), "white"))
    assert url.startswith("data:image/png;base64,")


def test_every_cli_starts_and_prints_help():
    """Smoke test: no script fails at import time or in argument parsing."""
    scripts = [p for d in ("data", "eval", "train", "demo") for p in sorted((ROOT / d).glob("*.py"))
               if p.name not in ("__init__.py", "core.py", "mcp_server.py")]
    assert len(scripts) >= 15
    for s in scripts:
        r = subprocess.run([sys.executable, str(s), "--help"], capture_output=True, text=True, cwd=ROOT, timeout=60)
        assert r.returncode == 0, f"{s.name}: {r.stderr[-300:]}"

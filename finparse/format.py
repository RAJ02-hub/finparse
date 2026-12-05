"""Output contract (Contract 2): prompt text, gold-target renderer, and parser.

The model answers with one UNITS line and a markdown table of signed values
as shown in the image:

    UNITS: thousands
    | Line item | 2025 | 2024 |
    | Net revenue | 84210 | 79655 |
    | Restructuring charges | -1204 | |

The parser is tolerant of layout (stray spaces, code fences, separator rows,
missing outer pipes) and strict about numbers: a cell is either a clean number,
an empty marker, or it is counted as unparseable. A few common baseline habits
(thousands commas, accounting parentheses, "$", "%") are normalised but
recorded in ``ParsedOutput.violations`` so they can be reported.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation

# --------------------------------------------------------------------------
# Units
# --------------------------------------------------------------------------

#: Canonical word written in the UNITS line for each table scale (power of 10).
SCALE_TO_WORD = {0: "ones", 3: "thousands", 6: "millions", 9: "billions"}

#: Words accepted when parsing a UNITS line (lower-cased, plural or singular).
WORD_TO_SCALE = {
    "ones": 0, "one": 0, "units": 0, "unit": 0, "dollars": 0, "dollar": 0, "usd": 0,
    "thousands": 3, "thousand": 3, "k": 3,
    "millions": 6, "million": 6, "mm": 6, "m": 6,
    "billions": 9, "billion": 9, "bn": 9, "b": 9,
}

# --------------------------------------------------------------------------
# Prompt
# --------------------------------------------------------------------------

SYSTEM_PROMPT = "You extract financial tables from images into a strict text format."

USER_PROMPT = """Read the financial table in the image and transcribe every number.

Answer in exactly this format and nothing else:
UNITS: <ones|thousands|millions|billions>
| Line item | <year> | <year> |
| <row label as shown> | <value> | <value> |

Rules:
- UNITS is the scale stated for the table (e.g. "in thousands"). Use "ones" if none is stated.
- One column per fiscal year, labelled with the 4-digit year only.
- Write values exactly as shown, without the scale applied, without commas or currency symbols.
- A value in parentheses is negative: write (1,204) as -1204.
- Leave a cell empty if the table shows no number there.
- Per-share amounts and share counts are written as shown."""


# --------------------------------------------------------------------------
# Data classes
# --------------------------------------------------------------------------

@dataclass
class Cell:
    row: str                 # row label as written by the model
    row_idx: int             # 0-based index of the data row in the output
    year: int | None         # header year of the column, None if the header has no year
    value: Decimal           # shown value, sign applied, scale NOT applied


@dataclass
class ParsedOutput:
    units_word: str | None = None      # raw word from the UNITS line
    scale: int | None = None           # power of 10, None if missing or unknown word
    years: list[int | None] = field(default_factory=list)   # one per value column
    cells: list[Cell] = field(default_factory=list)          # non-empty cells only
    n_rows: int = 0
    n_unparseable: int = 0             # cells that were neither a number nor empty
    violations: list[str] = field(default_factory=list)      # normalisations applied

    @property
    def has_units(self) -> bool:
        return self.scale is not None

    @property
    def format_ok(self) -> bool:
        """The 0.1 format term of the reward: UNITS line with a known word,
        a header with at least one year column, and at least one data row."""
        return self.has_units and any(y is not None for y in self.years) and self.n_rows > 0


# --------------------------------------------------------------------------
# Number parsing
# --------------------------------------------------------------------------

_EMPTY = {"", "-", "—", "–", "--", "n/a", "na", "nm", "*"}
_NUM_RE = re.compile(r"^-?(\d+(\.\d*)?|\.\d+)$")


def parse_number(raw: str) -> tuple[Decimal | None, bool, list[str]]:
    """Parse one cell.

    Returns ``(value, ok, violations)``. ``value`` is None for an empty cell.
    ``ok`` is False when the text is neither empty nor a number.
    """
    s = raw.strip().replace("−", "-")   # unicode minus
    if s.lower() in _EMPTY:
        return None, True, []
    viol: list[str] = []
    neg = False
    if s.startswith("(") and s.endswith(")"):
        neg, s = True, s[1:-1].strip()
        viol.append("parentheses")
    for sym, name in (("$", "currency"), ("%", "percent")):
        if sym in s:
            s = s.replace(sym, "").strip()
            viol.append(name)
    if "," in s:
        if not re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", s):
            return None, False, viol          # "1,20,4" is not a number
        s = s.replace(",", "")
        viol.append("commas")
    s = s.replace(" ", "")
    if not _NUM_RE.match(s):
        return None, False, viol
    try:
        v = Decimal(s)
    except InvalidOperation:
        return None, False, viol
    return (-v if neg else v), True, viol


# --------------------------------------------------------------------------
# Output parser
# --------------------------------------------------------------------------

_UNITS_RE = re.compile(
    r"^\s*\**\s*units?\s*\**\s*[:=]\s*\**\s*(?:in\s+)?(?:usd\s+|\$\s*)?([A-Za-z]+)", re.I)
_YEAR_RE = re.compile(r"(?<!\d)((?:19|20)\d{2})(?!\d)")
_SEP_RE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")


def _split_row(line: str) -> list[str]:
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    return [c.strip() for c in s.split("|")]


def parse_output(text: str) -> ParsedOutput:
    out = ParsedOutput()
    if not text:
        return out
    header_seen = False
    for line in text.splitlines():
        if not line.strip() or line.strip().startswith("```"):
            continue
        if out.units_word is None:
            m = _UNITS_RE.match(line)
            if m:
                out.units_word = m.group(1).lower()
                out.scale = WORD_TO_SCALE.get(out.units_word)
                continue
        if "|" not in line or _SEP_RE.match(line):
            continue
        cols = _split_row(line)
        if not header_seen:
            header_seen = True
            for h in cols[1:]:
                m = _YEAR_RE.search(h)
                out.years.append(int(m.group(1)) if m else None)
            continue
        label, values = cols[0], cols[1:]
        row_idx = out.n_rows
        out.n_rows += 1
        for j, raw in enumerate(values):
            year = out.years[j] if j < len(out.years) else None
            v, ok, viol = parse_number(raw)
            out.violations.extend(viol)
            if not ok:
                out.n_unparseable += 1
            elif v is not None:
                out.cells.append(Cell(row=label, row_idx=row_idx, year=year, value=v))
    return out


# --------------------------------------------------------------------------
# Gold target (for SFT) from a Contract 1 record
# --------------------------------------------------------------------------

def _fmt(v: float | Decimal) -> str:
    d = Decimal(str(v)).normalize()
    s = format(d, "f")
    return "0" if s in ("-0", "0") else s


def render_target(record: dict) -> str:
    """Render the gold answer string for a dataset record.

    Rows are grouped by ``row_idx`` when the record provides it (so two
    different rows that are both labelled "Total" stay separate), otherwise by
    the row label, in order of first appearance.
    """
    years = list(record["years"])
    rows: dict = {}
    for f in record["facts"]:
        key = f.get("row_idx", f["row"])
        r = rows.setdefault(key, {"label": f["row"], "vals": {}})
        r["vals"][f["year"]] = f["shown"]
    lines = [f"UNITS: {SCALE_TO_WORD[record['table_scale']]}",
             "| Line item | " + " | ".join(str(y) for y in years) + " |"]
    for r in rows.values():
        cells = [_fmt(r["vals"][y]) if y in r["vals"] else "" for y in years]
        lines.append(f"| {r['label']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)

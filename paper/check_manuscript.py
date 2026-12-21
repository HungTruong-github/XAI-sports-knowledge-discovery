"""Static checks for the manuscript (no LaTeX installation required).

1. Structure: balanced braces, matched environments, every \\ref has a \\label,
   every citation key exists in references.bib, every \\input / figure file exists,
   and every bibliography entry is cited.
2. Numbers: every decimal number and every large integer written in the prose of
   main.tex is looked up in the committed result files (CSV / JSON under results/).
   A number is accepted if some stored value rounds to it (as a value or as a
   percentage). Anything left over is listed for manual justification.

Run from the repository root:  python paper/check_manuscript.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
TEX = (PAPER / "main.tex").read_text(encoding="utf-8")
BIB = (PAPER / "references.bib").read_text(encoding="utf-8")

SOURCES = [
    "results/paper",
    "results/tables/official",
    "results/metadata/official",
    "results/tables/cross_league_laliga",
    "results/cross_league/official_5seed",
    "results/cross_league",
    "results/xai/official/mpnn/official_test",
]

# Numbers that are settings or derived quantities, not results. Each needs a reason.
ALLOWED = {
    "0.3": "top-k ratio (configs/xai.yaml)",
    "0.01": "noise sigma; read-out margin; p threshold wording",
    "0.02": "GNNExplainer learning rate (configs/xai.yaml)",
    "0.70": "alpha used in the ranking-stability analysis / frozen for La Liga",
    "0.9": "RBO persistence",
    "0.68": "684.2 ms per graph expressed in seconds",
    "2.2": "7799.9 s for 11,400 graphs expressed in hours",
    "2.4": "page margin",
    "7.4": "442.0 s PGExplainer training expressed in minutes",
    "0.05": "alpha grid step; also xA correlation of betweenness (-0.054)",
    "0.6": "table column width in cm",
    "1.4": "list indentation",
    "0.66": "figure width; also Jaccard 0.6608",
    "0.7": "figure width",
    "2.9": "table column width",
    "2.3": "table column width",
    "2.5": "table column width",
    "3.4": "table column width",
    "6.6": "table column width",
    "7.2": "table column width",
    "2.6": "table column width",
    "11.8": "table column width",
}

errors: list[str] = []
notes: list[str] = []


def strip_comments(text: str) -> str:
    return "\n".join(re.sub(r"(?<!\\)%.*$", "", line) for line in text.splitlines())


body = strip_comments(TEX)

# ---------------------------------------------------------------- structure ---
depth = 0
for i, ch in enumerate(body):
    if ch == "{" and (i == 0 or body[i - 1] != "\\"):
        depth += 1
    elif ch == "}" and (i == 0 or body[i - 1] != "\\"):
        depth -= 1
        if depth < 0:
            line = body.count("\n", 0, i) + 1
            errors.append(f"unbalanced '}}' near line {line}")
            depth = 0
if depth != 0:
    errors.append(f"unbalanced braces: {depth} unclosed '{{'")

stack: list[tuple[str, int]] = []
for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", body):
    kind, env = m.group(1), m.group(2)
    line = body.count("\n", 0, m.start()) + 1
    if kind == "begin":
        stack.append((env, line))
    elif not stack or stack[-1][0] != env:
        errors.append(
            f"\\end{{{env}}} at line {line} does not match {stack[-1] if stack else 'nothing'}"
        )
    else:
        stack.pop()
for env, line in stack:
    errors.append(f"\\begin{{{env}}} at line {line} is never closed")

if len(re.findall(r"(?<!\\)\$", body)) % 2:
    errors.append("odd number of unescaped $ signs")

labels = re.findall(r"\\label\{([^}]+)\}", body)
dupes = {x for x in labels if labels.count(x) > 1}
if dupes:
    errors.append(f"duplicate labels: {sorted(dupes)}")
refs = set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", body))
for r in sorted(refs - set(labels)):
    errors.append(f"\\ref to undefined label: {r}")
for lab in sorted(set(labels) - refs):
    notes.append(f"label never referenced: {lab}")

bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", BIB))
cited: set[str] = set()
for m in re.finditer(r"\\cite[tp]?\*?(?:\[[^\]]*\])*\{([^}]+)\}", body):
    cited.update(k.strip() for k in m.group(1).split(","))
for k in sorted(cited - bib_keys):
    errors.append(f"citation key missing from references.bib: {k}")
for k in sorted(bib_keys - cited):
    notes.append(f"bibliography entry never cited: {k}")

for f in re.findall(r"\\input\{([^}]+)\}", body):
    if not (PAPER / f"{f}.tex").exists():
        errors.append(f"\\input file missing: {f}.tex")
for f in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", body):
    if not (PAPER / "figures" / f"{f}.pdf").exists():
        errors.append(f"figure missing: figures/{f}.pdf")

if "\\todo{" in body:
    notes.append(
        f"{body.count(chr(92) + 'todo{') - 1} placeholders (\\todo) remain for the authors to fill in"
    )

# ------------------------------------------------------------------ numbers ---
values: list[float] = []


def harvest(obj) -> None:
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, (int, float)):
        values.append(float(obj))
    elif isinstance(obj, str):
        for tok in re.findall(r"-?\d+\.?\d*(?:[eE]-?\d+)?", obj):
            try:
                values.append(float(tok))
            except ValueError:
                pass
    elif isinstance(obj, dict):
        for v in obj.values():
            harvest(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            harvest(v)


for src in SOURCES:
    for path in sorted((ROOT / src).rglob("*")):
        if path.suffix == ".csv":
            df = pd.read_csv(path, encoding="utf-8-sig")
            for col in df.columns:
                harvest(df[col].tolist())
        elif path.suffix == ".json" and path.stat().st_size < 2_000_000:
            harvest(json.loads(path.read_text(encoding="utf-8")))

# derived quantities used in the prose
paired = pd.read_csv(ROOT / "results/tables/official/significance_tests.csv", encoding="utf-8-sig")
values += (
    (-paired["diff_a_minus_b"]).tolist()
    + (-paired["ci95_low"]).tolist()
    + (-paired["ci95_high"]).tolist()
)
gate = pd.read_csv(ROOT / "results/paper/xai_gate_d17_extended.csv", encoding="utf-8-sig")
values += (gate["fidelity_plus_mean"] - gate["fidelity_minus_mean"]).tolist()

abs_values = [abs(v) for v in values if v == v]


def supported(token: str) -> bool:
    d = len(token.split(".")[1]) if "." in token else 0
    target = abs(float(token))
    tol = 0.5 * 10 ** (-d) + 1e-9
    return any(abs(v - target) <= tol or abs(100 * v - target) <= tol for v in abs_values)


prose = re.sub(
    r"\\(?:label|ref|eqref|cite[tp]?|input|includegraphics|bibliography\w*|usepackage|documentclass)(?:\[[^\]]*\])?\{[^}]*\}",
    " ",
    body,
)
prose = prose.replace("{,}", "")
decimals = sorted(set(re.findall(r"(?<![\w.])\d+\.\d+(?![\w.]*\w*cm)", prose)))
integers = sorted({t for t in re.findall(r"(?<![\w.])\d{3,}(?![\w.])", prose)}, key=int)

unsupported = []
for tok in decimals:
    if supported(tok):
        continue
    if tok in ALLOWED:
        continue
    unsupported.append(tok)

INT_SETTINGS = {
    "2015",
    "120",
    "200",
    "256",
    "500",
    "100",
    "380",
    "190",
    "150",
    "1000",
    "10000",
    "11400",
    "2026",
    "5700",
    "445",
    "285",
    "314",
    "611",
    "1222",
    "147",
}
unsupported_int = [t for t in integers if not supported(t) and t not in INT_SETTINGS]

print(f"structure: {len(errors)} error(s)")
for e in errors:
    print("  ERROR", e)
for n in notes:
    print("  note ", n)
print(f"numbers: {len(decimals)} distinct decimals, {len(integers)} distinct integers checked")
print(f"  decimals not found in result files and not whitelisted: {unsupported or 'none'}")
print(f"  integers not found in result files and not whitelisted: {unsupported_int or 'none'}")
sys.exit(1 if errors or unsupported or unsupported_int else 0)

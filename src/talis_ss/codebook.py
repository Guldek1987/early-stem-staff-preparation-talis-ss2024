"""Text search for item codes in the TALIS Starting Strong 2024 codebook.

The codebook (xlsx) lists variable names and labels (item wording). Keyword matches are
proposed as candidates; every match must be checked manually."""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

# Keywords (English, as in the international codebook)
PATTERNS = {
    "stage": {
        "pre": r"(initial|pre-service|formal education|training programme).*(includ|cover|topic|content)",
        "pd": r"(professional development|last 12 months|past 12 months)",
        "need": r"(need|needs) for (professional development|training)|level of need",
    },
    "topic": {
        "eco": r"environment|sustainab|nature|ecolog",
        "digital": r"digital|ict|technolog",
        "lang": r"literacy|language|oral|vocabular",
        "math": r"numer|math",
        "sci": r"science|scientific",
        "arts": r"\bart|music|creativ|drama",
    },
    "self_efficacy": r"(to what extent|how well).*(can you|are you able)|self-efficacy",
    "math_practice": r"count|sort.*(shape|colou?r)|measur",
    "covariates": {
        "education": r"highest level of formal education",
        "experience": r"years.*(working|experience).*(ecec|early childhood)",
        "role": r"(role|position)",
        "age": r"\bage\b|year of birth|how old",
        "gender": r"\bsex\b|gender",
    },
    "leader": {
        "eco_activities": r"environment|sustainab|ecolog",
        "outdoor": r"outdoor|outside",
        "lack_digital": r"(shortage|lack|inadequa).*(digital|ict|technolog)",
        "lack_internet": r"internet",
    },
}


def read_codebook(path: Path) -> pd.DataFrame:
    """Read all xlsx sheets and find the variable and label columns."""
    frames = []
    for sheet, df in pd.read_excel(path, sheet_name=None, dtype=str).items():
        cols = {c.lower(): c for c in df.columns}
        name = next((cols[c] for c in cols if c in ("variable", "variable name", "name", "var")), None)
        label = next((cols[c] for c in cols if "label" in c or "question" in c or "description" in c), None)
        if name and label:
            sub = df[[name, label]].rename(columns={name: "variable", label: "label"})
            sub["sheet"] = sheet
            frames.append(sub.dropna())
    if not frames:
        raise ValueError(f"No variable/label columns in {path}")
    out = pd.concat(frames, ignore_index=True)
    out["variable"] = out["variable"].str.strip().str.lower()
    return out.drop_duplicates("variable")


def suggest(cb: pd.DataFrame) -> pd.DataFrame:
    rows = []
    lab = cb["label"].str.lower()
    for st, sp in PATTERNS["stage"].items():
        for tp, tpat in PATTERNS["topic"].items():
            hit = lab.str.contains(sp, regex=True) & lab.str.contains(tpat, regex=True)
            for _, r in cb[hit].iterrows():
                rows.append({"slot": f"{st}_{tp}", "variable": r["variable"], "label": r["label"]})
    for key in ("self_efficacy", "math_practice"):
        hit = lab.str.contains(PATTERNS[key], regex=True)
        for _, r in cb[hit].iterrows():
            rows.append({"slot": key, "variable": r["variable"], "label": r["label"]})
    for grp in ("covariates", "leader"):
        for key, pat in PATTERNS[grp].items():
            hit = lab.str.contains(pat, regex=True)
            for _, r in cb[hit].iterrows():
                rows.append({"slot": f"{grp}.{key}", "variable": r["variable"], "label": r["label"]})
    weights = cb[cb["variable"].str.match(r"^(staffwgt|cntrwgt|srwgt1|crwgt1|cntry|idcntry|idcentre|idstaff|target|isced)")]
    for _, r in weights.iterrows():
        rows.append({"slot": "design", "variable": r["variable"], "label": r["label"]})
    return pd.DataFrame(rows)


def run(codebook_dir: Path, out_csv: Path) -> pd.DataFrame:
    files = sorted(Path(codebook_dir).rglob("*.xls*"))
    if not files:
        raise FileNotFoundError(f"No xlsx in {codebook_dir}")
    sugg = pd.concat([suggest(read_codebook(f)).assign(file=f.name) for f in files], ignore_index=True)
    sugg.to_csv(out_csv, index=False, encoding="utf-8-sig")
    return sugg

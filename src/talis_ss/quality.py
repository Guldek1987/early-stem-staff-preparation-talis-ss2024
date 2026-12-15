"""Part 1. Data quality checks."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import STAGES, Config
from .survey import rep_cols

ADJ_LABEL = {0: "insufficient", 1: "poor", 2: "fair", 3: "good"}


def run(staff_all: pd.DataFrame, staff: pd.DataFrame, leaders: pd.DataFrame | None,
        cfg: Config, outdir: Path) -> dict:
    """Write quality tables and a markdown report; return the tables and the list of issues."""
    outdir.mkdir(parents=True, exist_ok=True)
    d = cfg.design
    cv, cen, sid = d["country_var"], d["centre_var"], d["staff_id_var"]
    lines = ["# Data quality report", ""]
    issues: list[str] = []

    todo = cfg.unresolved()
    if todo:
        issues.append(f"Variables not mapped to the codebook: {len(todo)} (TODO_*)")

    n_set = staff.groupby([cv, cen]).ngroups
    lines += ["## Sample", "",
              f"- Staff records in the international file: {len(staff_all):,}",
              f"- Systems in the file: {staff_all[cv].nunique()}",
              f"- Pre-primary (ISCED 02) analytic sample: {len(staff):,} staff, {n_set:,} settings, "
              f"{staff[cv].nunique()} systems", ""]
    exp = cfg["expected"]
    checks = []
    for label, got, want in (("ISCED 02 staff", len(staff), exp["n_staff_preprimary"]),
                             ("ISCED 02 settings", n_set, exp["n_centres_preprimary"]),
                             ("ISCED 02 systems", staff[cv].nunique(), exp["n_systems_preprimary"])):
        ok = got == want
        checks.append({"check": label, "observed": got, "expected": want, "match": ok})
        lines.append(f"- {label}: observed {got:,}, expected {want:,} - {'OK' if ok else 'MISMATCH'}")
        if not ok:
            issues.append(f"{label}: {got} != {want}")
    missing_c = sorted(set(cfg["countries"]) - set(staff[cv].unique()))
    if missing_c:
        issues.append(f"No data for systems: {', '.join(missing_c)}")

    per_c = staff.groupby(cv).agg(n_staff=(sid, "size"), n_settings=(cen, "nunique"))
    if leaders is not None and len(leaders):
        lv = leaders[leaders[cv].isin(cfg["countries"])]
        if d["level_var"] in lv.columns:
            lv = lv[lv[d["level_var"]] == d["level_value_preprimary"]]
        per_c["n_leaders"] = lv.groupby(cv).size()

    adj = d.get("adjudication_var")
    if adj and adj in staff.columns:
        a = staff.groupby(cv)[adj].first().map(ADJ_LABEL)
        per_c["adjudication"] = a
        per_c["in_main_analysis"] = a != "insufficient"
        lines += ["", "## OECD data adjudication (ADJRT24)", ""]
        lines += [f"- {c} ({cfg['countries'].get(c, c)}): {v}" for c, v in a.items()]
        bad = a[a == "insufficient"].index.tolist()
        if bad:
            issues.append("Adjudication 'insufficient' (outside the main average and pooled models): "
                          + ", ".join(bad))
        weak = a[a == "poor"].index.tolist()
        if weak:
            issues.append("Adjudication 'poor' (interpret with caution): " + ", ".join(weak))
    per_c.to_csv(outdir / "sample_by_system.csv")

    dup = int(staff.duplicated([cv, sid]).sum())
    lines += ["", "## Identifiers", f"- Duplicate (system, staff) identifiers: {dup}"]
    if dup:
        issues.append(f"Duplicate staff identifiers: {dup}")

    lines += ["", "## Weights"]
    w = d["staff_weight"]
    try:
        reps = rep_cols(staff, d["staff_rep_prefix"])
        bad_rep = int((staff[reps].isna() | (staff[reps] < 0)).any(axis=1).sum())
        lines += [f"- Replicate weights: {len(reps)} (Fay BRR, k = {d['fay_k']})",
                  f"- Rows with missing or negative replicate weights: {bad_rep}"]
        if bad_rep:
            issues.append(f"Invalid replicate weights: {bad_rep} rows")
    except KeyError as e:
        issues.append(str(e))
    bad_w = int((staff[w].isna() | (staff[w] <= 0)).sum())
    lines.append(f"- Rows with missing or non-positive final weight: {bad_w}")
    if bad_w:
        issues.append(f"Invalid final weight: {bad_w} rows")
    wsum = staff.groupby(cv)[w].agg(["sum", "min", "max", "count"])
    wsum["cv_weight"] = staff.groupby(cv)[w].std() / staff.groupby(cv)[w].mean()
    wsum.to_csv(outdir / "weights_by_system.csv")

    keyvars = [f"{st}_{name}" for name in cfg["domains"] for st in STAGES] + ["se_raw", "math_raw", "dse_raw"]
    present = [v for v in keyvars if v in staff.columns]
    miss = staff.groupby(cv)[present].apply(lambda g: g.isna().mean()).round(3)
    miss.loc["ALL"] = staff[present].isna().mean().round(3)
    miss.to_csv(outdir / "item_nonresponse_by_system.csv")
    lines += ["", "## Item non-response (share missing after recoding)", "", miss.to_markdown()]
    hi = miss.drop(index="ALL").stack()
    for (c, v), val in hi[hi > 0.2].items():
        issues.append(f"Non-response > 20%: {c} / {v} = {val:.0%}")

    org = [c for c in staff.columns if c.startswith("org_")]
    if org:
        rate = staff[org].notna().any(axis=1).mean()
        lines += ["", "## Leader questionnaire", f"- Staff with setting information: {rate:.1%}"]

    lines += ["", "## Issues", ""] + ([f"- {i}" for i in issues] or ["- None"])
    (outdir / "quality_report.md").write_text("\n".join(lines), encoding="utf-8")
    return {"issues": issues, "checks": pd.DataFrame(checks), "sample": per_c,
            "weights": wsum, "nonresponse": miss}

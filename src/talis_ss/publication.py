"""Publication tables 1-5 (and 2b, 4b) built from the saved result tables.

Part of the pipeline, so that `scripts/run_analysis.py` reproduces every table of the article
without the notebooks. Significance marks in Table 4 use Benjamini-Hochberg q-values
(see models.py for the definition of the test family); raw p and q are in models_pooled.csv.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import Config


def stars(q: float) -> str:
    if pd.isna(q):
        return ""
    return "***" if q < .001 else "**" if q < .01 else "*" if q < .05 else ""


def run(cfg: Config, out: Path) -> dict[str, pd.DataFrame]:
    pub = out / "publication"
    pub.mkdir(parents=True, exist_ok=True)
    cv = cfg.design["country_var"]
    names = cfg.names()
    res: dict[str, pd.DataFrame] = {}

    sample = pd.read_csv(out / "quality" / "sample_by_system.csv", index_col=0)
    cols = [c for c in ["n_staff", "n_settings", "n_leaders", "adjudication", "in_main_analysis"]
            if c in sample.columns]
    t1 = sample.assign(system=sample.index.map(names))[["system"] + cols]
    total = {"system": f"Total ({len(t1)} systems)", "adjudication": "", "in_main_analysis": ""}
    for c in ("n_staff", "n_settings", "n_leaders"):
        if c in t1:
            total[c] = t1[c].sum()
    if "in_main_analysis" in t1:
        main = t1[t1["in_main_analysis"].astype(str) == "True"]
        total_main = {"system": f"Main analysis ({len(main)} systems)", "adjudication": "",
                      "in_main_analysis": ""}
        for c in ("n_staff", "n_settings", "n_leaders"):
            if c in t1:
                total_main[c] = main[c].sum()
        t1.loc["MAIN"] = pd.Series(total_main)
    t1.loc["TOTAL"] = pd.Series(total)
    t1.to_csv(pub / "table1_sample.csv")
    res["table1"] = t1

    t2 = pd.read_csv(out / "descriptives" / "table2_shares.csv", header=[0, 1], index_col=0)
    t2.to_csv(pub / "table2_preparation_development_needs.csv")
    res["table2"] = t2
    p2b = out / "descriptives" / "table2b_digital_readiness.csv"
    if p2b.exists():
        t2b = pd.read_csv(p2b, index_col=0)
        t2b.to_csv(pub / "table2b_digital_readiness.csv")
        res["table2b"] = t2b

    prof = pd.read_csv(out / "descriptives" / "profiles_pre_long.csv")
    t3 = prof[prof[cv].str.startswith("AVERAGE")].assign(
        cell=lambda x: [f"{e * 100:.1f} ({s * 100:.1f})" for e, s in zip(x.est, x.se)])
    t3 = t3.pivot_table(index="profile", columns=cv, values="cell", aggfunc="first").rename(columns=names)
    t3.to_csv(pub / "table3_preparation_profiles.csv")
    res["table3"] = t3

    pooled = pd.read_csv(out / "models" / "models_pooled.csv")
    sel = pooled[pooled.term.str.match("pre_|pd_|_all3|org_") & ~pooled.model.str.startswith("M4_")].copy()
    sel["estimate"] = [f"{c:.3f} ({s:.3f}){stars(q)}" for c, s, q in zip(sel.coef, sel.se, sel.q_fdr)]
    t4 = sel.pivot_table(index="term", columns=["model", "outcome"], values="estimate", aggfunc="first")
    n = sel.groupby(["model", "outcome"])["n"].first()
    t4.loc["N (staff)"] = [f"{int(n[c]):,}" for c in t4.columns]
    t4.to_csv(pub / "table4_models.csv")
    res["table4"] = t4
    con = pd.read_csv(out / "models" / "contrasts_all3.csv")
    con.to_csv(pub / "table4b_all_three_contrasts.csv", index=False)
    res["table4b"] = con

    rb_path = out / "robustness" / "robustness_long.csv"
    if rb_path.exists():
        rb = pd.read_csv(rb_path)
        rb = rb[~rb.spec.str.startswith("R4")]
        rb["cell"] = [f"{c:.3f} ({s:.3f})" for c, s in zip(rb.coef, rb.se)]
        t5 = rb.pivot_table(index=["model", "term"], columns="spec", values="cell", aggfunc="first")
        t5 = t5[sorted(t5.columns, key=lambda s: int(s.split()[0][1:]))]
        loo = pd.read_csv(out / "robustness" / "robustness_loo_summary.csv").set_index(["model", "term"])
        t5["R4 leave-one-out range"] = [f"{a:.3f} to {b:.3f}" for a, b in
                                        zip(loo.loc[t5.index, "min"], loo.loc[t5.index, "max"])]
        t5.to_csv(pub / "table5_robustness.csv")
        res["table5"] = t5
    return res

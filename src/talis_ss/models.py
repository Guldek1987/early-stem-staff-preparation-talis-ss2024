"""Part 3. Models linking preparation with self-efficacy, practice and training needs.

Pooled models: system fixed effects, senate weights (every system contributes equally within
the estimation sample of each model), Fay BRR standard errors with the replicates of one system
at a time (the national samples are independent; survey.DEFAULT_VARIANCE). Associations are cross-sectional
and not causal.

Multiple testing (Benjamini-Hochberg):
- pooled models: one family = all reported preparation, PD, all-three, setting-condition terms
  and the all-three contrasts (3 vs 1, 3 vs 2); the M4 logit duplicates of the M4 LPM are
  secondary and not part of the family;
- system-specific models: one family per outcome (systems x terms).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import DOMAINS, Config
from .survey import Design, bh_fdr, brr_regression, contrast

PRE = [f"pre_{d}" for d in DOMAINS]
PD = [f"pd_{d}" for d in DOMAINS]
OUTCOMES = {"se_z": "Self-efficacy (z)", "math_z": "Numeracy practice (z)",
            "dse_z": "Digital self-efficacy (z)"}


def controls(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Control variables available in the data."""
    terms, cat = [], []
    for v in sorted(c for c in df.columns if c.startswith("cov_")):
        if df[v].notna().mean() > 0.5:
            terms.append(v)
            if df[v].nunique() <= 12:  # category codes -> dummies
                cat.append(v)
    return terms, cat


def tidy(res: pd.DataFrame, model: str, outcome: str) -> pd.DataFrame:
    out = res[~res["term"].str.startswith(("fe_", "const"))].copy()
    out.insert(0, "model", model)
    out.insert(1, "outcome", outcome)
    out["n"] = res.attrs["n"]
    if "r2" in res.attrs:
        out["r2"] = res.attrs["r2"]
    out.attrs = {}
    return out


def pooled(df: pd.DataFrame, cfg: Config, des: Design,
           variance: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    cv = cfg.design["country_var"]
    sdf = df.copy()
    ctl, cat = controls(sdf)
    out, contrasts = [], []

    for y, lab in OUTCOMES.items():
        if y not in sdf.columns or sdf[y].notna().sum() < 50:
            continue
        # M1: separate domains of initial preparation and PD
        r = brr_regression(sdf, y, PRE + PD + ctl, des, categorical=cat, fe=cv, senate=cv, variance=variance)
        out.append(tidy(r, "M1_domains", lab))
        # M2: number of domains in initial preparation (reference: none)
        r2 = brr_regression(sdf, y, ["pre_n_cat"] + PD + ctl, des,
                            categorical=["pre_n_cat"] + cat, fe=cv, senate=cv, variance=variance)
        r2.attrs["ref"] = "pre_n_cat_" + str(sorted(sdf["pre_n_cat"].dropna().unique())[0])
        out.append(tidy(r2, "M2_n_domains", lab))
        # contrast: all three domains versus none / one / two
        for b in ("pre_n_cat_0", "pre_n_cat_1", "pre_n_cat_2"):
            if b != r2.attrs["ref"] and b not in set(r2["term"]):
                continue  # category absent from the data
            c = contrast(r2, "pre_n_cat_3", b)
            contrasts.append({"outcome": lab, "contrast": f"3 vs {b[-1]}", "n": r2.attrs["n"], **c})
        # M3: all three together beyond the sum of single domains
        sdf["_all3"] = sdf["pre_all3"]
        r3 = brr_regression(sdf, y, PRE + ["_all3"] + PD + ctl, des, categorical=cat, fe=cv, senate=cv, variance=variance)
        out.append(tidy(r3, "M3_synergy", lab))

    # M4: training need in a domain ~ initial preparation + PD in the same domain
    for d in DOMAINS:
        y = f"need_{d}"
        if sdf[y].notna().sum() < 50:
            continue
        r = brr_regression(sdf, y, [f"pre_{d}", f"pd_{d}"] + ctl, des,
                           family="binomial", categorical=cat, fe=cv, senate=cv, variance=variance)
        out.append(tidy(r, f"M4_need_{d}", f"Training need: {d} (logit)"))
        r = brr_regression(sdf, y, [f"pre_{d}", f"pd_{d}"] + ctl, des, categorical=cat, fe=cv, senate=cv, variance=variance)
        out.append(tidy(r, f"M4lpm_need_{d}", f"Training need: {d} (LPM)"))

    # M5: setting conditions - shortage of digital resources and digital training need
    org = [c for c in ("org_lack_digital", "org_lack_internet") if c in sdf.columns
           and sdf[c].notna().mean() > 0.5]
    if org and sdf["need_digital"].notna().sum() >= 50:
        r = brr_regression(sdf, "need_digital", ["pre_digital", "pd_digital"] + org + ctl, des,
                           family="binomial", categorical=cat, fe=cv, senate=cv, variance=variance)
        out.append(tidy(r, "M5_org_digital", "Training need: digital + setting conditions (logit)"))

    # M6 (H5): high digital self-efficacy ("quite a bit" / "a lot") ~ preparation + PD, LPM
    if "dse_high" in sdf.columns and sdf["dse_high"].notna().sum() >= 50:
        r = brr_regression(sdf, "dse_high", PRE + PD + ctl, des, categorical=cat, fe=cv, senate=cv, variance=variance)
        out.append(tidy(r, "M6lpm_dse_high", "High digital self-efficacy (LPM)"))

    tab = pd.concat(out, ignore_index=True)
    con = pd.DataFrame(contrasts)
    key = (tab["term"].str.startswith(("pre_", "pd_", "_all3", "org_"))
           & ~tab["model"].str.startswith("M4_"))
    tab["q_fdr"] = np.nan
    con["q_fdr"] = np.nan
    # 3 vs 0 is the pre_n_cat_3 coefficient itself and is already in the family
    ckey = con["note"].eq("") if len(con) else pd.Series(dtype=bool)
    p_all = np.concatenate([tab.loc[key, "p"].to_numpy(), con.loc[ckey, "p"].to_numpy()])
    q_all = bh_fdr(p_all)
    tab.loc[key, "q_fdr"] = q_all[:key.sum()]
    con.loc[ckey, "q_fdr"] = q_all[key.sum():]
    if len(con):
        ref = tab[tab["model"].eq("M2_n_domains") & tab["term"].eq("pre_n_cat_3")].set_index("outcome")["q_fdr"]
        con.loc[~ckey, "q_fdr"] = con.loc[~ckey, "outcome"].map(ref)
    tab.attrs["fdr_family_size"] = len(p_all)
    return tab, con


def by_country_models(df: pd.DataFrame, cfg: Config, des: Design) -> pd.DataFrame:
    """M1 estimated separately in every system - heterogeneity of associations."""
    cv = cfg.design["country_var"]
    rows = []
    for c, sub in df.groupby(cv):
        ctl, cat = controls(sub)
        for y in OUTCOMES:
            if y not in sub.columns or sub[y].notna().sum() < 100:
                continue
            try:
                r = brr_regression(sub, y, PRE + PD + ctl, des, categorical=cat)
            except np.linalg.LinAlgError:
                continue
            t = tidy(r, "M1_country", y)
            t.insert(0, cv, c)
            rows.append(t[t["term"].isin(PRE + PD)])
    if not rows:
        return pd.DataFrame()
    out = pd.concat(rows, ignore_index=True)
    out["q_fdr"] = out.groupby("outcome")["p"].transform(lambda p: pd.Series(bh_fdr(p.to_numpy()), index=p.index))
    return out


def run(df: pd.DataFrame, cfg: Config, des: Design, outdir: Path) -> dict[str, pd.DataFrame]:
    outdir.mkdir(parents=True, exist_ok=True)
    tab, con = pooled(df, cfg, des)
    tab.to_csv(outdir / "models_pooled.csv", index=False)
    con.to_csv(outdir / "contrasts_all3.csv", index=False)
    res = {"pooled": tab, "contrasts": con}
    if cfg["analysis"]["run_country_models"]:
        bc = by_country_models(df, cfg, des)
        bc.to_csv(outdir / "models_by_country.csv", index=False)
        res["by_country"] = bc
    return res

"""Part 4. Robustness checks.

R0  main specification (M1 / M4)
R1  code 6 "logically not applicable" as missing (staff with a programme / PD only)
R2  no control variables
R3  unweighted estimation, cluster-robust SE by setting
R4  leave one system out
R5  training need = "high" only
R6  all systems, including adjudication rating "insufficient" (main analysis excludes them)
R7  three-item numeracy index (SS2G30A/D/F) instead of the six-item index
R8  missing control variables kept as a separate category (fewer complete-case exclusions)
"""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd

from . import recode
from .config import DOMAINS, Config
from .models import PD, PRE, controls
from .survey import Design, brr_regression

# (outcome, model label, terms reported)
M1_KEYS = [("se_z", "M1 self-efficacy", PRE),
           ("math_z", "M1 numeracy practice", PRE),
           ("dse_z", "M1 digital self-efficacy", ["pre_digital", "pd_digital"])]


def _key(df: pd.DataFrame, cfg: Config, des: Design, spec: str, use_controls: bool = True) -> list[dict]:
    cv = cfg.design["country_var"]
    sdf = df
    ctl, cat = controls(sdf) if use_controls else ([], [])
    rows = []
    for y, model, terms in M1_KEYS:
        if y not in sdf.columns or sdf[y].notna().sum() < 50:
            continue
        r = brr_regression(sdf, y, PRE + PD + ctl, des, categorical=cat, fe=cv, senate=cv)
        for _, x in r[r["term"].isin(terms)].iterrows():
            rows.append({"spec": spec, "model": model, "term": x["term"],
                         "coef": x["coef"], "se": x["se"], "p": x["p"], "n": r.attrs["n"]})
    for d in DOMAINS:
        y = f"need_{d}"
        if sdf[y].notna().sum() < 50:
            continue
        r = brr_regression(sdf, y, [f"pre_{d}", f"pd_{d}"] + ctl, des, categorical=cat, fe=cv, senate=cv)
        x = r[r["term"] == f"pre_{d}"].iloc[0]
        rows.append({"spec": spec, "model": f"M4 training need {d} (LPM)", "term": x["term"],
                     "coef": x["coef"], "se": x["se"], "p": x["p"], "n": r.attrs["n"]})
    return rows


def _unweighted(df: pd.DataFrame, cfg: Config) -> list[dict]:
    import statsmodels.formula.api as smf
    cv, cen = cfg.design["country_var"], cfg.design["centre_var"]
    ctl, cat = controls(df)
    rhs = " + ".join(PRE + PD + [f"C({c})" if c in cat else c for c in ctl] + [f"C({cv})"])
    rows = []
    sub = df.dropna(subset=["se_z"] + PRE + PD + ctl).copy()
    sub["_cl"] = sub[cv].astype(str) + "_" + sub[cen].astype(str)
    m = smf.ols(f"se_z ~ {rhs}", data=sub).fit(cov_type="cluster", cov_kwds={"groups": sub["_cl"]})
    for t in PRE:
        rows.append({"spec": "R3 unweighted, cluster-robust SE", "model": "M1 self-efficacy", "term": t,
                     "coef": m.params[t], "se": m.bse[t], "p": m.pvalues[t], "n": int(m.nobs)})
    return rows


def run(staff_raw: pd.DataFrame, df_all: pd.DataFrame, cfg: Config, des: Design, outdir: Path,
        exclude: list[str] | None = None) -> pd.DataFrame:
    outdir.mkdir(parents=True, exist_ok=True)
    cv = cfg.design["country_var"]
    exclude = exclude or []
    staff_raw = staff_raw[~staff_raw[cv].isin(exclude)]
    df = df_all[~df_all[cv].isin(exclude)]
    rows = _key(df, cfg, des, "R0 main")

    cfg_na = copy.deepcopy(cfg)
    cfg_na.raw["coding"]["logical_na_as_no"] = False
    rows += _key(recode.build(staff_raw, cfg_na), cfg_na, des, "R1 code 6 as missing")

    rows += _key(df, cfg, des, "R2 no controls", use_controls=False)
    rows += _unweighted(df, cfg)

    for c in sorted(df[cv].unique()):
        rows += [dict(r, spec=f"R4 without {c}") for r in _key(df[df[cv] != c], cfg, des, "R4")]

    cfg_hi = copy.deepcopy(cfg)
    cfg_hi.raw["coding"]["need_high_values"] = cfg["coding"]["need_high_values"][-1:]
    df_hi = recode.build(staff_raw, cfg_hi)
    rows += [r for r in _key(df_hi, cfg_hi, des, "R5 high need only")
             if r["model"].startswith("M4")]

    if exclude:
        rows += _key(df_all, cfg, des, f"R6 all {df_all[cv].nunique()} systems")

    if "math3_z" in df.columns:
        d3 = df.drop(columns=["math_z"]).rename(columns={"math3_z": "math_z"})
        rows += [r for r in _key(d3, cfg, des, "R7 three-item numeracy index")
                 if r["model"] == "M1 numeracy practice"]

    d8 = df.copy()
    for c in [c for c in d8.columns if c.startswith("cov_")]:
        d8[c] = d8[c].fillna(-1)          # -1 = "missing" category
    rows += _key(d8, cfg, des, "R8 missing controls as a category")

    out = pd.DataFrame(rows)
    out.to_csv(outdir / "robustness_long.csv", index=False)
    # summary: leave-one-out range and sign stability
    loo = out[out["spec"].str.startswith("R4")]
    base = out[out["spec"] == "R0 main"].set_index(["model", "term"])["coef"]
    summ = loo.groupby(["model", "term"])["coef"].agg(["min", "max"])
    summ["base"] = base
    summ["same_sign_all"] = loo.groupby(["model", "term"]).apply(
        lambda g: bool((np.sign(g["coef"]) == np.sign(base.get(g.name, np.nan))).all()))
    summ.to_csv(outdir / "robustness_loo_summary.csv")
    return out

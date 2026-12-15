"""Part 5. Additional sensitivity analyses requested in pre-submission review.

R9   numeracy practice measured with the OECD scale S2PRONUR instead of the six-item index
R10  general self-efficacy as the mean of the nine SS2G24 items without SS2G24H (digital item)
R11  BRR variance with replicates applied to one system at a time (independent systems)
R12  extended controls: employment status, group size, share of disadvantaged children,
     number of staff working with the group
R13  outcomes standardised within each system instead of on the pooled metric
R14  eight separate profiles of initial preparation instead of the number of domains
R11 is also applied to the whole family of 79 pooled tests (r11_fdr.csv), and R12 is split into
the main specification on the R12 sample and R12 itself (sample change vs added controls).
Also: M2 contrasts and the M3 all-three term under R1, R2, R3, R4, R6 and R8, and R3 for
every outcome.

Diagnostics: VIF and correlations of the exposures, heterogeneity of system-specific
coefficients (Q, I^2, tau^2), paired differences between domains (H1), missing-data
patterns, the complete list of the 79 pooled tests in the FDR family, and reliability of the
numeracy indices with the number of complete cases and McDonald's omega.
"""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from . import recode
from .config import DOMAINS, Config
from .models import OUTCOMES, PD, PRE, controls, pooled
from .survey import (Design, _wls, brr_regression, by_country, contrast, design_matrix,
                     wmean)

EXTRA_CONTROLS = {"cov_x_employment": ("s2sempgr", [1, 2]),
                  "cov_x_groupsize": ("s2snumchdtg", [1, 2, 3]),
                  "cov_x_disadv": ("s2sprptgdis", [1, 2]),
                  "cov_x_staffn": ("s2sumstafftggr", [1, 2])}
SE_ITEMS = [f"ss2g24{c}" for c in "abcdefghij"]


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _z(s: pd.Series, w: pd.Series, grp: pd.Series) -> pd.Series:
    return recode._wz(s, w, grp)


def _z_within(s: pd.Series, w: pd.Series, grp: pd.Series) -> pd.Series:
    out = pd.Series(np.nan, index=s.index)
    for g in grp.unique():
        m = (grp == g) & s.notna()
        if m.sum() < 2:
            continue
        mu = np.average(s[m], weights=w[m])
        sd = np.sqrt(np.average((s[m] - mu) ** 2, weights=w[m]))
        out[grp == g] = (s[grp == g] - mu) / sd
    return out


def add_outcomes(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Alternative outcomes for R9, R10 and R14 (df is the main-analysis sample)."""
    df = df.copy()
    cv, w = cfg.design["country_var"], df[cfg.design["staff_weight"]]
    miss = cfg["coding"].get("missing_codes_numeric", [])
    raw = pd.to_numeric(df["s2pronur"], errors="coerce")
    df["pronur_raw"] = raw.where(~raw.isin(miss))
    df["pronur_z"] = _z(df["pronur_raw"], w, df[cv])
    items = df[SE_ITEMS].apply(pd.to_numeric, errors="coerce")
    items = items.where(~items.isin(cfg["coding"]["missing_codes"]))
    nine = [c for c in SE_ITEMS if c != "ss2g24h"]
    m = items[nine].mean(axis=1)
    m[items[nine].notna().sum(axis=1) < 7] = np.nan
    df["se9_raw"] = m
    df["se9_z"] = _z(m, w, df[cv])
    for y in ("se_raw", "math_raw", "dse_raw"):
        df[y.replace("_raw", "_zw")] = _z_within(df[y], w, df[cv])
    return df


def add_extra_controls(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for new, (col, valid) in EXTRA_CONTROLS.items():
        s = pd.to_numeric(df[col], errors="coerce") if col in df.columns else pd.Series(np.nan, index=df.index)
        df[new] = s.where(s.isin(valid))
    return df


def _row(spec, model, outcome, term, coef, se, p, n, **kw):
    return {"spec": spec, "model": model, "outcome": outcome, "term": term,
            "coef": coef, "se": se, "p": p, "n": n, **kw}


def key_models(df: pd.DataFrame, cfg: Config, des: Design, spec: str,
               outcomes: dict[str, str] | None = None, use_controls: bool = True,
               extra: bool = False) -> list[dict]:
    """M1 terms, M2 contrasts (3 vs 0/1/2) and the M3 all-three term for each outcome."""
    cv = cfg.design["country_var"]
    outcomes = outcomes or OUTCOMES
    ctl, cat = controls(df) if use_controls else ([], [])
    if not extra:
        ctl = [c for c in ctl if not c.startswith("cov_x_")]
        cat = [c for c in cat if not c.startswith("cov_x_")]
    rows = []
    for y, lab in outcomes.items():
        r = brr_regression(df, y, PRE + PD + ctl, des, categorical=cat, fe=cv, senate=cv)
        for _, x in r[r["term"].isin(PRE + PD)].iterrows():
            rows.append(_row(spec, "M1", lab, x["term"], x["coef"], x["se"], x["p"], r.attrs["n"]))
        r2 = brr_regression(df, y, ["pre_n_cat"] + PD + ctl, des,
                            categorical=["pre_n_cat"] + cat, fe=cv, senate=cv)
        for b in ("pre_n_cat_0", "pre_n_cat_1", "pre_n_cat_2"):
            c = contrast(r2, "pre_n_cat_3", b)
            rows.append(_row(spec, "M2", lab, f"3 vs {b[-1]}", c["est"], c["se"], c["p"], r2.attrs["n"]))
        d3 = df.assign(_all3=df["pre_all3"])
        r3 = brr_regression(d3, y, PRE + ["_all3"] + PD + ctl, des, categorical=cat, fe=cv, senate=cv)
        x = r3[r3["term"] == "_all3"].iloc[0]
        rows.append(_row(spec, "M3", lab, "all three", x["coef"], x["se"], x["p"], r3.attrs["n"]))
    return rows


def need_models(df: pd.DataFrame, cfg: Config, des: Design, spec: str, extra: bool = False) -> list[dict]:
    cv = cfg.design["country_var"]
    ctl, cat = controls(df)
    if not extra:
        ctl = [c for c in ctl if not c.startswith("cov_x_")]
        cat = [c for c in cat if not c.startswith("cov_x_")]
    rows = []
    for d in DOMAINS:
        r = brr_regression(df, f"need_{d}", [f"pre_{d}", f"pd_{d}"] + ctl, des,
                           categorical=cat, fe=cv, senate=cv)
        for t in (f"pre_{d}", f"pd_{d}"):
            x = r[r["term"] == t].iloc[0]
            rows.append(_row(spec, "M4 LPM", f"Training need: {d}", t, x["coef"], x["se"], x["p"], r.attrs["n"]))
    return rows


# --------------------------------------------------------------------------
# R11: replicates applied to one system at a time
# --------------------------------------------------------------------------
def brr_independent(df: pd.DataFrame, y: str, terms: list[str], des: Design,
                    categorical: list[str], fe: str, senate: str) -> pd.DataFrame:
    """Point estimates as in brr_regression; two BRR variances:
    se_joint - replicate g applied to all systems at once (main analysis);
    se_indep - replicate g applied to system c only, the other systems keep their final
               weights; V = 1/(G(1-k)^2) * sum_c sum_g (b_cg - b)^2."""
    X, names, ok = design_matrix(df, [y] + terms, categorical, fe)
    yi = names.index(y)
    yv = X[:, yi]
    X = np.delete(X, yi, axis=1)
    names = names[:yi] + names[yi + 1:]
    W = des.W(df)[ok]
    grp = df[senate].to_numpy()[ok]
    for gv in pd.unique(grp):
        m = grp == gv
        W[m] = W[m] / W[m].sum(axis=0) * 1000.0
    b0 = _wls(X, yv, W[:, 0])
    joint = np.array([_wls(X, yv, W[:, g + 1]) for g in range(des.G)])
    ss = np.zeros_like(b0)
    for gv in pd.unique(grp):
        m = grp == gv
        for g in range(des.G):
            w = W[:, 0].copy()
            w[m] = W[m, g + 1]
            ss += (_wls(X, yv, w) - b0) ** 2
    out = pd.DataFrame({"term": names, "coef": b0,
                        "se_joint": np.sqrt(des.factor * ((joint - b0) ** 2).sum(axis=0)),
                        "se_indep": np.sqrt(des.factor * ss)})
    out["ratio"] = out["se_indep"] / out["se_joint"]
    out.attrs["n"] = int(ok.sum())
    return out


def r11(df: pd.DataFrame, cfg: Config, des: Design) -> pd.DataFrame:
    cv = cfg.design["country_var"]
    ctl, cat = controls(df)
    ctl = [c for c in ctl if not c.startswith("cov_x_")]
    cat = [c for c in cat if not c.startswith("cov_x_")]
    rows = []
    specs = []
    for y, lab in OUTCOMES.items():
        specs.append(("M1", lab, y, PRE + PD + ctl, cat, PRE + PD))
        specs.append(("M3", lab, y, PRE + ["pre_all3"] + PD + ctl, cat, ["pre_all3"]))
    for d in DOMAINS:
        specs.append(("M4 LPM", f"Training need: {d}", f"need_{d}",
                      [f"pre_{d}", f"pd_{d}"] + ctl, cat, [f"pre_{d}", f"pd_{d}"]))
    specs.append(("M6 LPM", "High digital self-efficacy", "dse_high", PRE + PD + ctl, cat,
                  ["pre_digital", "pd_digital"]))
    for model, lab, y, terms, c, keep in specs:
        r = brr_independent(df, y, terms, des, c, cv, cv)
        r = r[r["term"].isin(keep)]
        for _, x in r.iterrows():
            rows.append({"model": model, "outcome": lab, "term": x["term"], "coef": x["coef"],
                         "se_joint": x["se_joint"], "se_indep": x["se_indep"], "ratio": x["ratio"],
                         "p_joint": 2 * stats.norm.sf(abs(x["coef"] / x["se_joint"])),
                         "p_indep": 2 * stats.norm.sf(abs(x["coef"] / x["se_indep"])),
                         "n": r.attrs["n"]})
    return pd.DataFrame(rows)


def r11_family(df: pd.DataFrame, cfg: Config, des: Design, models_dir: Path) -> pd.DataFrame:
    """All 79 tests of the pooled FDR family with the by-system replicate variance (R11):
    p- and q-values under both variance estimators and whether the q < 0.05 decision changes."""
    base = df.drop(columns=[c for c in df.columns if c.startswith("cov_x_")])  # main controls only
    tab, con = pooled(base, cfg, des, variance="by_system")
    key = ["model", "outcome", "term"]
    fam_i = tab[tab["q_fdr"].notna()][key + ["coef", "se", "p", "q_fdr"]]
    c = con[con["note"].isna() | con["note"].eq("")].rename(columns={"est": "coef", "contrast": "term"})
    c["model"] = "M2 contrast"
    fam_i = pd.concat([fam_i, c[key + ["coef", "se", "p", "q_fdr"]]], ignore_index=True)
    fam_j = fdr_family(models_dir)[key + ["coef", "se", "p", "q_fdr", "n"]]
    out = fam_j.merge(fam_i.drop(columns="coef"), on=key, suffixes=("_joint", "_indep"), how="outer")
    out["se_ratio"] = out["se_indep"] / out["se_joint"]
    out["sig_joint"] = out["q_fdr_joint"] < 0.05
    out["sig_indep"] = out["q_fdr_indep"] < 0.05
    out["decision_changed"] = out["sig_joint"] != out["sig_indep"]
    return out.sort_values("p_joint").reset_index(drop=True)


def wald_contrasts(df: pd.DataFrame, cfg: Config, des: Design) -> pd.DataFrame:
    """Direct tests of coefficient differences (1-df Wald tests with BRR SE of the difference):
    preparation vs. PD in the same domain for training need (M4 LPM), and the digital terms vs.
    the environmental and content-area terms for digital self-efficacy (M1). Main controls,
    senate weights, system fixed effects; joint and by-system replicate variance."""
    cv = cfg.design["country_var"]
    base = df.drop(columns=[c for c in df.columns if c.startswith("cov_x_")])
    ctl, cat = controls(base)
    specs = [(f"Training need: {d}", f"need_{d}", [f"pre_{d}", f"pd_{d}"] + ctl, [(f"pre_{d}", f"pd_{d}")])
             for d in DOMAINS]
    specs.append(("Digital self-efficacy (z)", "dse_z", PRE + PD + ctl,
                  [("pre_digital", "pre_eco"), ("pre_digital", "pre_content"),
                   ("pd_digital", "pd_eco"), ("pd_digital", "pd_content")]))
    rows = []
    for lab, y, terms, pairs in specs:
        res = {v: brr_regression(base, y, terms, des, categorical=cat, fe=cv, senate=cv, variance=v)
               for v in ("joint", "by_system")}
        for a, b in pairs:
            cj, ci = contrast(res["joint"], a, b), contrast(res["by_system"], a, b)
            rows.append({"outcome": lab, "contrast": f"{a} - {b}", "diff": cj["est"],
                         "se": cj["se"], "lo": cj["est"] - 1.96 * cj["se"], "hi": cj["est"] + 1.96 * cj["se"],
                         "chi2": (cj["est"] / cj["se"]) ** 2, "p": cj["p"],
                         "se_by_system": ci["se"], "p_by_system": ci["p"], "n": res["joint"].attrs["n"]})
    return pd.DataFrame(rows)


def r12_sample(df: pd.DataFrame) -> pd.DataFrame:
    """Staff with valid values on all four extended controls (the R12 sample)."""
    return df[df[list(EXTRA_CONTROLS)].notna().all(axis=1)]


# --------------------------------------------------------------------------
# R3 (unweighted, cluster-robust) for every outcome and for M2/M3
# --------------------------------------------------------------------------
def unweighted_all(df: pd.DataFrame, cfg: Config) -> list[dict]:
    import statsmodels.formula.api as smf
    cv, cen = cfg.design["country_var"], cfg.design["centre_var"]
    ctl, cat = controls(df)
    ctl = [c for c in ctl if not c.startswith("cov_x_")]
    cterm = [f"C({c})" if c in cat else c for c in ctl] + [f"C({cv})"]
    spec = "R3 unweighted, cluster-robust SE"
    rows = []
    for y, lab in OUTCOMES.items():
        sub = df.dropna(subset=[y] + PRE + PD + ctl).copy()
        sub["_cl"] = sub[cv].astype(str) + "_" + sub[cen].astype(str)
        kw = dict(cov_type="cluster", cov_kwds={"groups": sub["_cl"]})
        m = smf.ols(f"{y} ~ " + " + ".join(PRE + PD + cterm), data=sub).fit(**kw)
        for t in PRE + PD:
            rows.append(_row(spec, "M1", lab, t, m.params[t], m.bse[t], m.pvalues[t], int(m.nobs)))
        sub["_n"] = sub["pre_n_cat"].astype(str)
        m2 = smf.ols(f"{y} ~ C(_n, Treatment('3')) + " + " + ".join(PD + cterm), data=sub).fit(**kw)
        for b in "012":
            t = f"C(_n, Treatment('3'))[T.{b}]"
            rows.append(_row(spec, "M2", lab, f"3 vs {b}", -m2.params[t], m2.bse[t], m2.pvalues[t], int(m2.nobs)))
        m3 = smf.ols(f"{y} ~ " + " + ".join(PRE + ["pre_all3"] + PD + cterm), data=sub).fit(**kw)
        rows.append(_row(spec, "M3", lab, "all three", m3.params["pre_all3"], m3.bse["pre_all3"],
                         m3.pvalues["pre_all3"], int(m3.nobs)))
    for d in DOMAINS:
        y = f"need_{d}"
        sub = df.dropna(subset=[y, f"pre_{d}", f"pd_{d}"] + ctl).copy()
        sub["_cl"] = sub[cv].astype(str) + "_" + sub[cen].astype(str)
        m = smf.ols(f"{y} ~ pre_{d} + pd_{d} + " + " + ".join(cterm), data=sub).fit(
            cov_type="cluster", cov_kwds={"groups": sub["_cl"]})
        for t in (f"pre_{d}", f"pd_{d}"):
            rows.append(_row(spec, "M4 LPM", f"Training need: {d}", t, m.params[t], m.bse[t],
                             m.pvalues[t], int(m.nobs)))
    return rows


# --------------------------------------------------------------------------
# R17: eight profiles
# --------------------------------------------------------------------------
PROFILE_ORDER = ["none", "E", "D", "C", "E+D", "E+C", "D+C", "E+D+C"]


def profiles_model(df: pd.DataFrame, cfg: Config, des: Design) -> pd.DataFrame:
    cv = cfg.design["country_var"]
    ctl, cat = controls(df)
    ctl = [c for c in ctl if not c.startswith("cov_x_")]
    cat = [c for c in cat if not c.startswith("cov_x_")]
    d = df.copy()
    d["prof"] = pd.Categorical(d["pre_profile"], categories=PROFILE_ORDER)
    rows = []
    for y, lab in OUTCOMES.items():
        r = brr_regression(d, y, ["prof"] + PD + ctl, des, categorical=["prof"] + cat, fe=cv, senate=cv)
        sub = d.dropna(subset=[y, "prof"] + PD + ctl)
        for p in PROFILE_ORDER[1:]:
            t = f"prof_{p}"
            x = r[r["term"] == t]
            if x.empty:
                continue
            x = x.iloc[0]
            rows.append({"outcome": lab, "profile": p, "coef_vs_none": x["coef"], "se": x["se"],
                         "p": x["p"], "n_profile": int((sub["prof"] == p).sum()), "n": r.attrs["n"]})
        rows.append({"outcome": lab, "profile": "none", "coef_vs_none": 0.0, "se": np.nan, "p": np.nan,
                     "n_profile": int((sub["prof"] == "none").sum()), "n": r.attrs["n"]})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# diagnostics
# --------------------------------------------------------------------------
def collinearity(df: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    """VIF of the exposures in M1 and M3 (weighted by senate weights, with controls and system
    fixed effects), condition number of the standardised exposure block, and the correlation
    matrix (phi coefficients) of the exposures."""
    cv, w = cfg.design["country_var"], cfg.design["staff_weight"]
    ctl, cat = controls(df)
    ctl = [c for c in ctl if not c.startswith("cov_x_")]
    cat = [c for c in cat if not c.startswith("cov_x_")]
    rows = []
    for model, ex in (("M1", PRE + PD), ("M3", PRE + ["pre_all3"] + PD)):
        X, names, ok = design_matrix(df, ["se_z"] + ex + ctl, cat, cv)
        names = list(names)
        ww = df[w].to_numpy(float)[ok]
        g = df[cv].to_numpy()[ok]
        for gv in pd.unique(g):
            ww[g == gv] /= ww[g == gv].sum()
        Xd = np.delete(X, names.index("se_z"), axis=1)
        nm = [n for n in names if n != "se_z"]
        sw = np.sqrt(ww)
        for t in ex:
            j = nm.index(t)
            others = np.delete(Xd, j, axis=1)
            beta, *_ = np.linalg.lstsq(others * sw[:, None], Xd[:, j] * sw, rcond=None)
            res = Xd[:, j] - others @ beta
            mu = np.average(Xd[:, j], weights=ww)
            r2 = 1 - np.average(res ** 2, weights=ww) / np.average((Xd[:, j] - mu) ** 2, weights=ww)
            rows.append({"model": model, "term": t, "vif": 1 / (1 - r2), "r2_on_others": r2})
        E = df.loc[ok, ex].to_numpy(float)
        E = (E - E.mean(0)) / E.std(0)
        sv = np.linalg.svd(E, compute_uv=False)
        rows.append({"model": model, "term": "condition number (exposures)", "vif": sv[0] / sv[-1],
                     "r2_on_others": np.nan})
    corr = df[PRE + ["pre_all3"] + PD].corr()
    return pd.DataFrame(rows), corr


def heterogeneity(bc: pd.DataFrame) -> pd.DataFrame:
    """DerSimonian-Laird random-effects summary of system-specific M1 coefficients."""
    rows = []
    for (o, t), g in bc.groupby(["outcome", "term"]):
        b, s = g["coef"].to_numpy(), g["se"].to_numpy()
        w = 1 / s ** 2
        bf = (w * b).sum() / w.sum()
        Q = (w * (b - bf) ** 2).sum()
        k = len(b)
        C = w.sum() - (w ** 2).sum() / w.sum()
        tau2 = max(0.0, (Q - (k - 1)) / C)
        I2 = max(0.0, (Q - (k - 1)) / Q) if Q > 0 else 0.0
        wr = 1 / (s ** 2 + tau2)
        br = (wr * b).sum() / wr.sum()
        rows.append({"outcome": o, "term": t, "k": k, "min": b.min(), "max": b.max(),
                     "re_mean": br, "re_se": np.sqrt(1 / wr.sum()), "Q": Q,
                     "p_Q": stats.chi2.sf(Q, k - 1), "I2": I2, "tau2": tau2, "tau": np.sqrt(tau2)})
    return pd.DataFrame(rows)


def paired_differences(df: pd.DataFrame, cfg: Config, des: Design) -> pd.DataFrame:
    """Within-person differences between domains (digital minus other) with BRR SE."""
    cv = cfg.design["country_var"]
    rows = []
    for st in ("pre", "pd", "need"):
        for other in ("eco", "content"):
            d = df.copy()
            d["_diff"] = d[f"{st}_digital"] - d[f"{st}_{other}"]
            t = by_country(d, cv, lambda s: wmean(s, "_diff", des))
            t["stage"] = st
            t["contrast"] = f"digital - {other}"
            rows.append(t)
    return pd.concat(rows, ignore_index=True)


def missing_patterns(df: pd.DataFrame, staff: pd.DataFrame, cfg: Config, des: Design) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Coverage of the complete-case samples by system and model, with reasons for exclusion;
    comparison of included and excluded staff on observed characteristics."""
    cv = cfg.design["country_var"]
    ctl = [c for c in controls(df)[0] if not c.startswith("cov_x_")]
    rows = []
    for y in list(OUTCOMES) + [f"need_{d}" for d in DOMAINS]:
        ex = PRE + PD if y in OUTCOMES else [f"pre_{y[5:]}", f"pd_{y[5:]}"]
        for c, g in df.groupby(cv):
            cc = g[[y] + ex + ctl].notna().all(axis=1)
            rows.append({"outcome": y, cv: c, "n": len(g), "n_complete": int(cc.sum()),
                         "pct_complete": 100 * cc.mean(),
                         "pct_missing_outcome": 100 * g[y].isna().mean(),
                         "pct_missing_exposure": 100 * g[ex].isna().any(axis=1).mean(),
                         "pct_missing_controls": 100 * g[ctl].isna().any(axis=1).mean()})
    cov = pd.DataFrame(rows)
    # included vs excluded (M1 general self-efficacy sample)
    d = df.copy()
    d["_in"] = d[["se_z"] + PRE + PD + ctl].notna().all(axis=1).astype(float)
    comp = []
    chars = {"pre_eco": "Prepared: environmental", "pre_digital": "Prepared: digital",
             "pre_content": "Prepared: content areas", "se_z": "General self-efficacy (z)",
             "math_z": "Numeracy practice (z)", "dse_z": "Digital self-efficacy (z)"}
    d["edu_high"] = (d["cov_education"] == 3).astype(float).where(d["cov_education"].notna())
    d["exp_4plus"] = (d["cov_experience"] == 2).astype(float).where(d["cov_experience"].notna())
    d["role_teacher"] = (d["cov_role"] == 1).astype(float).where(d["cov_role"].notna())
    chars.update({"edu_high": "ISCED 6 or higher", "exp_4plus": "Experience 4+ years",
                  "role_teacher": "Leader or teacher"})
    for v, lab in chars.items():
        for grpv, glab in ((1.0, "included"), (0.0, "excluded")):
            sub = d[d["_in"] == grpv]
            t = by_country(sub, cv, lambda s: wmean(s, v, des))
            a = t[t[cv] == "AVERAGE"].iloc[0]
            comp.append({"variable": lab, "group": glab, "est": a["est"], "se": a["se"], "n": a["n"]})
    comp = pd.DataFrame(comp)
    # structural missingness (code 8 = not administered) in the raw items
    raw = staff[staff[cv].isin(df[cv].unique())]
    items = sorted({i for dom in cfg["domains"].values() for st in ("pre", "pd", "need") for i in dom[st]})
    s8 = []
    for c, g in raw.groupby(cv):
        for i in items:
            v = pd.to_numeric(g[i], errors="coerce")
            s8.append({cv: c, "item": i, "pct_not_administered": 100 * (v == 8).mean(),
                       "pct_omitted": 100 * (v == 9).mean()})
    s8 = pd.DataFrame(s8)
    cov.attrs["structural"] = s8
    return cov, comp


def fdr_family(models_dir: Path) -> pd.DataFrame:
    tab = pd.read_csv(models_dir / "models_pooled.csv")
    con = pd.read_csv(models_dir / "contrasts_all3.csv")
    fam = tab[tab["q_fdr"].notna()][["model", "outcome", "term", "coef", "se", "p", "q_fdr", "n"]].copy()
    c = con[con["note"].isna() | con["note"].eq("")].copy()
    c = c.rename(columns={"est": "coef", "contrast": "term"})
    c["model"] = "M2 contrast"
    fam = pd.concat([fam, c[["model", "outcome", "term", "coef", "se", "p", "q_fdr", "n"]]],
                    ignore_index=True)
    fam = fam.sort_values("p").reset_index(drop=True)
    fam.insert(0, "rank", np.arange(1, len(fam) + 1))
    return fam


def omega(x: pd.DataFrame) -> float:
    """McDonald's omega total from a one-factor ML model of the item correlation matrix."""
    from statsmodels.multivariate.factor import Factor
    x = x.dropna()
    if len(x) < 30:
        return np.nan
    fa = Factor(x.to_numpy(float), n_factor=1, method="ml").fit()
    lam = np.abs(fa.loadings[:, 0])
    return lam.sum() ** 2 / (lam.sum() ** 2 + (1 - lam ** 2).sum())


def reliability(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    from .descriptives import cronbach_alpha
    cv = cfg.design["country_var"]
    sets = {"6 items (A-F)": [f"ss2g30{c}" for c in "abcdef"],
            "5 items, S2PRONUR (A-D, F)": [f"ss2g30{c}" for c in "abcdf"],
            "3 items (A, D, F)": [f"ss2g30{c}" for c in "adf"]}
    rows = []
    groups = list(df.groupby(cv)) + [("ALL", df)]
    for c, g in groups:
        r = {cv: c, "n_staff": len(g)}
        for lab, it in sets.items():
            x = g[it].apply(pd.to_numeric, errors="coerce")
            x = x.where(x.isin([1, 2, 3, 4, 5]))
            r[f"alpha {lab}"] = cronbach_alpha(x)
            r[f"omega {lab}"] = omega(x)
            r[f"n complete {lab}"] = int(x.notna().all(axis=1).sum())
        rows.append(r)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
def run(prep, cfg: Config, outdir: Path, models_dir: Path) -> dict[str, pd.DataFrame]:
    """prep: pipeline.Prepared."""
    outdir.mkdir(parents=True, exist_ok=True)
    cv = cfg.design["country_var"]
    des = prep.des
    df = add_extra_controls(add_outcomes(prep.df_main, cfg))
    res: dict[str, pd.DataFrame] = {}

    rows = key_models(df, cfg, des, "R0 main")
    rows += need_models(df, cfg, des, "R0 main")
    rows += key_models(df, cfg, des, "R9 OECD numeracy scale S2PRONUR",
                       outcomes={"pronur_z": OUTCOMES["math_z"]})
    rows += key_models(df, cfg, des, "R10 self-efficacy without SS2G24H",
                       outcomes={"se9_z": OUTCOMES["se_z"]})
    d12 = r12_sample(df)
    rows += key_models(d12, cfg, des, "R12a main controls, R12 sample")
    rows += need_models(d12, cfg, des, "R12a main controls, R12 sample")
    rows += key_models(df, cfg, des, "R12 extended controls", extra=True)
    rows += need_models(df, cfg, des, "R12 extended controls", extra=True)
    rows += key_models(df, cfg, des, "R13 within-system standardisation",
                       outcomes={"se_zw": OUTCOMES["se_z"], "math_zw": OUTCOMES["math_z"],
                                 "dse_zw": OUTCOMES["dse_z"]})
    # R18: M2 and M3 under the existing robustness specifications
    m23 = lambda rr: [r for r in rr if r["model"] in ("M2", "M3")]  # noqa: E731
    cfg_na = copy.deepcopy(cfg)
    cfg_na.raw["coding"]["logical_na_as_no"] = False
    df_na = recode.build(prep.staff, cfg_na, z_exclude=prep.insufficient)
    df_na = df_na[~df_na[cv].isin(prep.insufficient)]
    rows += m23(key_models(df_na, cfg_na, des, "R1 code 6 as missing"))
    rows += m23(key_models(df, cfg, des, "R2 no controls", use_controls=False))
    rows += unweighted_all(df, cfg)
    for c in sorted(df[cv].unique()):
        rows += [dict(r, spec=f"R4 without {c}") for r in m23(key_models(df[df[cv] != c], cfg, des, "R4"))]
    rows += m23(key_models(prep.df, cfg, des, f"R6 all {prep.df[cv].nunique()} systems"))
    d8 = df.copy()
    for c in [c for c in d8.columns if c.startswith("cov_") and not c.startswith("cov_x_")]:
        d8[c] = d8[c].fillna(-1)
    rows += m23(key_models(d8, cfg, des, "R8 missing controls as a category"))
    key = pd.DataFrame(rows)
    key.to_csv(outdir / "sensitivity_long.csv", index=False)
    res["long"] = key

    res["r11"] = r11(df, cfg, des)
    res["r11_fdr"] = r11_family(df, cfg, des, models_dir)
    res["wald"] = wald_contrasts(df, cfg, des)
    res["profiles"] = profiles_model(df, cfg, des)
    vif, corr = collinearity(df, cfg)
    res["vif"], res["corr"] = vif, corr
    bc = pd.read_csv(models_dir / "models_by_country.csv")
    res["heterogeneity"] = heterogeneity(bc)
    res["paired"] = paired_differences(df, cfg, des)
    cov, comp = missing_patterns(df, prep.staff, cfg, des)
    res["coverage"], res["included_excluded"] = cov, comp
    res["structural_missing"] = cov.attrs["structural"]
    res["fdr_family"] = fdr_family(models_dir)
    res["reliability"] = reliability(prep.df, cfg)
    for k, v in res.items():
        if k == "long":
            continue
        v.to_csv(outdir / f"{k}.csv", index=(k == "corr"))
    return res

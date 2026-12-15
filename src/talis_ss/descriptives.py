"""Part 2. Coverage of the three domains in initial preparation, professional development and training needs."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import DOMAINS, Config
from .recode import CONTENT_SUB
from .survey import Design, by_country, wmean, wmean_diff

STAGE_LABEL = {"pre": "Initial preparation", "pd": "Professional development (12 months)",
               "need": "Training need"}


def fmt(est: float, se: float, pct: bool = True) -> str:
    if pd.isna(est):
        return "—"
    k = 100 if pct else 1
    return f"{est * k:.1f} ({se * k:.1f})"


def shares(df: pd.DataFrame, cfg: Config, des: Design) -> pd.DataFrame:
    """Staff shares by domain × stage, by system and on average."""
    cv = cfg.design["country_var"]
    rows = []
    vars_ = [(st, d) for st in ("pre", "pd", "need") for d in DOMAINS]
    vars_ += [(st, s) for st in ("pre", "pd", "need") for s in CONTENT_SUB]
    vars_ += [("pre", "all3"), ("pd", "all3")]
    for st, d in vars_:
        v = f"{st}_{d}"
        if v not in df.columns or df[v].notna().sum() == 0:
            continue
        t = by_country(df, cv, lambda s: wmean(s, v, des), min_n=cfg.design["min_cell_n"])
        t["stage"], t["domain"] = st, d
        rows.append(t)
    return pd.concat(rows, ignore_index=True)


DIGITAL_LABEL = {"dse_high": "High digital self-efficacy",
                 "bar_digital_skills": "Barrier to PD: lack of digital skills",
                 "bar_digital_access": "Barrier to PD: no access to digital tools"}


def digital_readiness(df: pd.DataFrame, cfg: Config, des: Design) -> pd.DataFrame:
    """Shares with high digital self-efficacy and with digital barriers to PD, by system."""
    cv = cfg.design["country_var"]
    rows = []
    for v in DIGITAL_LABEL:
        if v not in df.columns or df[v].notna().sum() == 0:
            continue
        t = by_country(df, cv, lambda s: wmean(s, v, des), min_n=cfg.design["min_cell_n"])
        t["indicator"] = v
        rows.append(t)
    for g in (1, 0):  # high digital self-efficacy by digital preparation
        sub = df[df["pre_digital"] == g]
        t = by_country(sub, cv, lambda s: wmean(s, "dse_high", des))
        t["indicator"] = f"dse_high | pre_digital={g}"
        rows.append(t)
    return pd.concat(rows, ignore_index=True)


def cronbach_alpha(x: pd.DataFrame) -> float:
    x = x.dropna()
    k = x.shape[1]
    if len(x) < 10 or k < 2:
        return np.nan
    return k / (k - 1) * (1 - x.var(ddof=1).sum() / x.sum(axis=1).var(ddof=1))


def reliability(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Cronbach's alpha of the numeracy indices by system and overall (unweighted)."""
    cv = cfg.design["country_var"]
    out = {}
    for key, lab in (("math_practice", "numeracy, 6 items"), ("math_practice_3", "numeracy, 3 items")):
        if key not in cfg["outcomes"]:
            continue
        items = [c for c in cfg["outcomes"][key]["items"] if c in df.columns]
        a = df.groupby(cv)[items].apply(cronbach_alpha)
        a.loc["ALL"] = cronbach_alpha(df[items])
        out[lab] = a
    t = pd.DataFrame(out)
    t["n"] = df.groupby(cv).size()
    t.loc["ALL", "n"] = len(df)
    return t


def profiles(df: pd.DataFrame, cfg: Config, des: Design, stage: str = "pre") -> pd.DataFrame:
    """Distribution of preparation profiles (none / E / D / C / E+D … / E+D+C)."""
    cv = cfg.design["country_var"]
    col = f"{stage}_profile"
    sub = df[df[col].notna()].copy()
    rows = []
    for prof in sorted(sub[col].unique(), key=lambda s: (s.count("+"), s)):
        sub["_ind"] = (sub[col] == prof).astype(float)
        t = by_country(sub, cv, lambda s: wmean(s, "_ind", des))
        t["profile"] = prof
        rows.append(t)
    for k in range(4):
        sub["_ind"] = (sub[f"{stage}_n"] == k).astype(float)
        t = by_country(sub, cv, lambda s: wmean(s, "_ind", des))
        t["profile"] = f"n={k}"
        rows.append(t)
    out = pd.concat(rows, ignore_index=True)
    out["stage"] = stage
    return out


def need_by_preservice(df: pd.DataFrame, cfg: Config, des: Design) -> pd.DataFrame:
    """Training need among staff with and without the domain in initial preparation."""
    cv = cfg.design["country_var"]
    rows = []
    for d in DOMAINS:
        pre, need = f"pre_{d}", f"need_{d}"
        if df[[pre, need]].dropna().empty:
            continue
        for g in (1, 0):
            sub = df[df[pre] == g]
            t = by_country(sub, cv, lambda s: wmean(s, need, des))
            t["domain"], t["group"] = d, f"pre={g}"
            rows.append(t)
        t = by_country(df, cv, lambda s: wmean_diff(s, need, pre, des))
        t["domain"], t["group"] = d, "diff(1-0)"
        rows.append(t)
    return pd.concat(rows, ignore_index=True)


def wide_table(long: pd.DataFrame, cfg: Config, index: list[str], pct: bool = True) -> pd.DataFrame:
    cv = cfg.design["country_var"]
    long = long.copy()
    long["cell"] = [fmt(e, s, pct) + ("†" if f is True else "")
                    for e, s, f in zip(long["est"], long["se"],
                                       long.get("flag_small_n", pd.Series(False, index=long.index)))]
    names = cfg.names()
    long["country"] = long[cv].map(names).fillna(long[cv])
    w = long.pivot_table(index="country", columns=index, values="cell", aggfunc="first")
    order = [names[c] for c in cfg["countries"]] + [v for k, v in names.items() if k.startswith("AVERAGE")]
    w = w.reindex([o for o in order if o in w.index])
    # column order: first appearance in the long table
    first = list(dict.fromkeys(map(tuple, long[index].to_numpy())))
    if len(index) == 1:
        first = [f[0] for f in first]
    return w[[c for c in first if c in w.columns]]


def run(df: pd.DataFrame, cfg: Config, des: Design, outdir: Path) -> dict[str, pd.DataFrame]:
    outdir.mkdir(parents=True, exist_ok=True)
    res = {}
    res["shares"] = shares(df, cfg, des)
    res["profiles_pre"] = profiles(df, cfg, des, "pre")
    res["profiles_pd"] = profiles(df, cfg, des, "pd")
    res["need_by_pre"] = need_by_preservice(df, cfg, des)
    if "dse_high" in df.columns:
        res["digital_readiness"] = digital_readiness(df, cfg, des)
    for k, v in res.items():
        v.to_csv(outdir / f"{k}_long.csv", index=False)
    main = res["shares"][res["shares"]["domain"].isin(DOMAINS + ("all3",))]
    wide_table(main, cfg, ["stage", "domain"]).to_csv(outdir / "table2_shares.csv")
    wide_table(res["need_by_pre"], cfg, ["domain", "group"]).to_csv(outdir / "table4_need_by_pre.csv")
    wide_table(res["profiles_pre"], cfg, ["profile"]).to_csv(outdir / "table3_profiles_pre.csv")
    if "digital_readiness" in res:
        wide_table(res["digital_readiness"], cfg, ["indicator"]).to_csv(
            outdir / "table2b_digital_readiness.csv")
    res["reliability"] = reliability(df, cfg)
    res["reliability"].to_csv(outdir / "reliability_numeracy.csv")
    return res

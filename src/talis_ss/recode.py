"""Analytic variables: preparation in three domains, training needs, preparation
profiles, self-efficacy and numeracy practice."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import DOMAINS, Config
from .io import recode_missing

CONTENT_SUB = ("lang", "math", "sci", "arts")
DOMAIN_SHORT = {"eco": "E", "digital": "D", "content": "C"}


def _binary(s: pd.Series, yes: list, no: list) -> pd.Series:
    out = pd.Series(np.nan, index=s.index)
    out[s.isin(yes)] = 1.0
    out[s.isin(no)] = 0.0
    return out


def _combine(frame: pd.DataFrame, rule: str) -> pd.Series:
    """Combine items: any - at least one "yes"; all - every item "yes"."""
    if frame.shape[1] == 1:
        return frame.iloc[:, 0]
    if rule == "any":
        s = frame.max(axis=1, skipna=True)
        s[frame.notna().sum(axis=1) == 0] = np.nan
        # "no" only if at least half of the items were answered
        undecided = (s == 0) & (frame.notna().sum(axis=1) < frame.shape[1] / 2)
        s[undecided] = np.nan
        return s
    if rule == "all":
        s = frame.min(axis=1, skipna=False)
        # one "no" gives 0 regardless of missing items
        s[(frame == 0).any(axis=1)] = 0.0
        return s
    raise ValueError(f"Unknown combination rule: {rule}")


OUTCOME_PREFIX = {"self_efficacy": "se", "math_practice": "math",
                  "math_practice_3": "math3", "digital_self_efficacy": "dse"}


def _scale(df: pd.DataFrame, items: list[str], min_items: int) -> pd.Series:
    present = [i for i in items if i in df.columns]
    if not present:
        return pd.Series(np.nan, index=df.index)
    m = df[present].mean(axis=1, skipna=True)
    m[df[present].notna().sum(axis=1) < min(min_items, len(present))] = np.nan
    return m


def _wz(s: pd.Series, w: pd.Series, group: pd.Series | None = None,
        ref: pd.Series | None = None) -> pd.Series:
    """z-score. Mean and SD come from the reference rows (ref, default all rows).
    With group, the weights are rescaled so that every system has the same total weight
    among the rows with a valid value (senate weights), as in the pooled models. The mean is
    the grand mean of the main-analysis systems and the SD is the total SD around that grand
    mean (it includes differences between systems as well as within them), with every system
    counted equally; it does not depend on population size or on systems outside the main
    analysis. Within-system standardisation is sensitivity analysis R13."""
    ok = s.notna() & w.notna()
    if ref is not None:
        ok &= ref.astype(bool)
    ww = w[ok].astype(float)
    if group is not None:
        ww = ww / ww.groupby(group[ok]).transform("sum")
    mu = np.average(s[ok], weights=ww)
    sd = np.sqrt(np.average((s[ok] - mu) ** 2, weights=ww))
    return (s - mu) / sd


def build(df: pd.DataFrame, cfg: Config, content_rule: str | None = None,
          z_exclude: list[str] | None = None) -> pd.DataFrame:
    """Return a copy of df with analytic variables:

    pre_eco, pre_digital, pre_content (0/1)            - initial preparation
    pd_eco,  pd_digital,  pd_content  (0/1)            - PD in the last 12 months
    need_eco, need_digital, need_content (0/1)         - moderate or high training need
    pre_lang, pre_math, pre_sci, pre_arts (and pd_/need_) - separate content areas, if itemised
    pre_n, pd_n (0–3), pre_all3, pd_all3, pre_profile, pd_profile
    se_raw, se_z    - self-efficacy (raw and z-score)
    math_raw, math_z - frequency of numeracy activities (six items)
    math3_raw, math3_z - three-item numeracy index (robustness)
    dse_raw, dse_z, dse_high - self-efficacy in using digital tools (SS2G24H)
    z-scores are standardised on the main-analysis systems (all systems except z_exclude)
    with senate weights, so one SD unit is the same in every specification.
    bar_digital_skills, bar_digital_access - PD barriers (agree / strongly agree)
    """
    rule = content_rule or cfg["content_rule"]
    cod = cfg["coding"]
    df = df.copy()

    item_cols = []
    for dom in cfg["domains"].values():
        for st in ("pre", "pd", "need"):
            item_cols += dom[st]
    for o in cfg["outcomes"].values():
        item_cols += o["items"]
    barriers = {k: v for k, v in cfg.raw.get("pd_barriers", {}).items() if isinstance(v, str)}
    item_cols += list(barriers.values())
    num_cols = [c["var"] for c in cfg["covariates"].values() if c["type"] == "numeric"]
    item_cols += [c["var"] for c in cfg["covariates"].values() if c["type"] != "numeric"]
    item_cols = list(dict.fromkeys(item_cols))
    df = recode_missing(df, item_cols, cod["missing_codes"])
    df = recode_missing(df, num_cols, cod.get("missing_codes_numeric", []))

    for name, dom in cfg["domains"].items():
        for st in ("pre", "pd"):
            cols = [c for c in dom[st] if c in df.columns]
            if not cols:
                df[f"{st}_{name}"] = np.nan
                continue
            no = list(cod["no_values"])
            if cod.get("logical_na_as_no", False) and cod.get("logical_na_code") is not None:
                no.append(cod["logical_na_code"])  # no programme / no PD -> domain not received
            b = pd.DataFrame({c: _binary(df[c], cod["yes_values"], no) for c in cols})
            df[f"{st}_{name}"] = _combine(b, rule if name == "content" else "any")
            if name == "content" and len(cols) == len(CONTENT_SUB):
                for sub, c in zip(CONTENT_SUB, dom[st]):
                    if c in b:
                        df[f"{st}_{sub}"] = b[c]
        cols = [c for c in dom["need"] if c in df.columns]
        if cols:
            other = [v for v in cod["need_all_values"] if v not in cod["need_high_values"]]
            b = pd.DataFrame({c: _binary(df[c], cod["need_high_values"], other) for c in cols})
            # combined need: moderate/high in at least one area
            df[f"need_{name}"] = _combine(b, "any")
            if name == "content" and len(cols) == len(CONTENT_SUB):
                for sub, c in zip(CONTENT_SUB, dom["need"]):
                    if c in b:
                        df[f"need_{sub}"] = b[c]
        else:
            df[f"need_{name}"] = np.nan

    for st in ("pre", "pd"):
        cols = [f"{st}_{d}" for d in DOMAINS]
        complete = df[cols].notna().all(axis=1)
        df[f"{st}_n"] = df[cols].sum(axis=1).where(complete)
        df[f"{st}_all3"] = (df[f"{st}_n"] == 3).astype(float).where(complete)
        df[f"{st}_profile"] = df[cols].apply(
            lambda r: "+".join(DOMAIN_SHORT[d] for d, v in zip(DOMAINS, r) if v == 1) or "none"
            if r.notna().all() else np.nan, axis=1)
        # levels for models: 0 / 1 / 2 / all 3 domains
        df[f"{st}_n_cat"] = df[f"{st}_n"].map({0: "0", 1: "1", 2: "2", 3: "3"})

    w = df[cfg.design["staff_weight"]]
    cv = cfg.design["country_var"]
    zref = ~df[cv].isin(z_exclude or [])
    for key, prefix in OUTCOME_PREFIX.items():
        if key not in cfg["outcomes"]:
            continue
        o = cfg["outcomes"][key]
        if o.get("scale_var") and o["scale_var"] in df.columns:
            raw = pd.to_numeric(df[o["scale_var"]], errors="coerce")
            raw = raw.where(~raw.isin(cod.get("missing_codes_numeric", [])))
        else:
            raw = _scale(df, o["items"], o["min_items"])
        df[f"{prefix}_raw"] = raw
        df[f"{prefix}_z"] = _wz(raw, w, df[cv], zref) if raw.notna().any() else np.nan
        if o.get("high_values"):
            df[f"{prefix}_high"] = raw.isin(o["high_values"]).astype(float).where(raw.notna())

    agree = cfg.raw.get("pd_barriers", {}).get("agree_values", [3, 4])
    for key, col in barriers.items():
        s = pd.to_numeric(df[col], errors="coerce") if col in df.columns else pd.Series(np.nan, index=df.index)
        df[f"bar_{key}"] = s.isin(agree).astype(float).where(s.notna())

    # covariates under standard names
    for key, c in cfg["covariates"].items():
        df[f"cov_{key}"] = df[c["var"]] if c["var"] in df.columns else np.nan

    # setting conditions (if the leader file is merged)
    lv = cfg["leader_vars"]
    for key in ("lack_digital", "lack_internet"):
        col = f"l_{lv[key]}"
        if col in df.columns:
            s = pd.to_numeric(df[col], errors="coerce")
            s = s.where(~s.isin(cod["missing_codes"]))
            df[f"org_{key}"] = s.isin(lv["hindrance_values"]).astype(float).where(s.notna())
    for key in ("eco_activities", "outdoor"):
        col = f"l_{lv[key]}"
        if col in df.columns:
            s = pd.to_numeric(df[col], errors="coerce")
            df[f"org_{key}"] = s.where(~s.isin(cod["missing_codes"]))
    return df

"""Reading TALIS Starting Strong 2024 files (CSV, SPSS, Stata, R)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config


def read_any(path: Path) -> pd.DataFrame:
    """Read CSV/.sav/.dta/.rds/.parquet; column names are lower-cased."""
    path = Path(path)
    suf = path.suffix.lower()
    if suf == ".csv":
        # OECD exports may use ";" as separator: detect automatically
        df = pd.read_csv(path, sep=None, engine="python", encoding_errors="replace")
    elif suf == ".sav":
        import pyreadstat
        df, _ = pyreadstat.read_sav(str(path), apply_value_formats=False,
                                    user_missing=False)
    elif suf == ".dta":
        df = pd.read_stata(path, convert_categoricals=False)
    elif suf in (".rds", ".rdata"):
        import pyreadr  # optional dependency
        res = pyreadr.read_r(str(path))
        df = next(iter(res.values()))
    elif suf == ".parquet":
        df = pd.read_parquet(path)
    else:
        raise ValueError(f"Unknown file format: {path}")
    df.columns = [c.lower() for c in df.columns]
    return df


def recode_missing(df: pd.DataFrame, cols: list[str], codes: list[int]) -> pd.DataFrame:
    """Missing-value codes (omitted, not administered) -> NaN."""
    cols = [c for c in cols if c in df.columns]
    df[cols] = df[cols].apply(pd.to_numeric, errors="coerce")
    df[cols] = df[cols].where(~df[cols].isin(codes), np.nan)
    return df


def load_staff(cfg: Config) -> pd.DataFrame:
    return read_any(cfg.path("staff_file"))


def load_leaders(cfg: Config) -> pd.DataFrame:
    return read_any(cfg.path("leader_file"))


def filter_preprimary(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    d = cfg.design
    lv = d["level_var"]
    if lv not in df.columns:
        raise KeyError(f"Level variable '{lv}' not found. Check design.level_var.")
    out = df[df[lv] == d["level_value_preprimary"]].copy()
    keep = set(cfg["countries"].keys())
    out = out[out[d["country_var"]].isin(keep)]
    return out


def merge_leader(staff: pd.DataFrame, leaders: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Attach leader-reported setting conditions to every staff member."""
    d = cfg.design
    lv = cfg["leader_vars"]
    cols = [v for k, v in lv.items() if isinstance(v, str) and v in leaders.columns]
    keys = [d["country_var"], d["centre_var"]]
    if d["level_var"] in leaders.columns:
        leaders = leaders[leaders[d["level_var"]] == d["level_value_preprimary"]]
    sub = leaders[keys + cols].drop_duplicates(keys)
    sub = sub.rename(columns={c: f"l_{c}" for c in cols})
    return staff.merge(sub, on=keys, how="left", validate="many_to_one")

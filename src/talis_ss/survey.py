"""Estimation with replicate weights (Fay's balanced repeated replication), as in TALIS Starting Strong.

Sampling variance:  V(θ) = 1 / (G · (1 − k)²) · Σ_g (θ_g − θ)²,
where G is the number of replicates, k the Fay coefficient (0.5) and θ_g the estimate on replicate g.

System average ("TALIS SS average") = unweighted mean of system estimates,
SE = sqrt(Σ SE_c²) / C (systems are independent samples).
"""
from __future__ import annotations

import re
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


def rep_cols(df: pd.DataFrame, prefix: str) -> list[str]:
    pat = re.compile(rf"^{re.escape(prefix)}(\d+)$")
    cols = [(int(m.group(1)), c) for c in df.columns if (m := pat.match(c))]
    if not cols:
        raise KeyError(f"No replicate weights with prefix '{prefix}'")
    return [c for _, c in sorted(cols)]


@dataclass
class Design:
    weight: str
    reps: list[str]
    k: float = 0.5

    @property
    def G(self) -> int:
        return len(self.reps)

    @property
    def factor(self) -> float:
        return 1.0 / (self.G * (1.0 - self.k) ** 2)

    def W(self, df: pd.DataFrame) -> np.ndarray:
        """Weight matrix n × (G+1): column 0 is the final weight, then replicates."""
        return df[[self.weight] + self.reps].to_numpy(dtype=float)

    def se(self, theta: np.ndarray, theta_reps: np.ndarray) -> np.ndarray:
        """theta: (p,), theta_reps: (G, p) → SE (p,)."""
        d = theta_reps - theta[None, :]
        return np.sqrt(self.factor * np.nansum(d ** 2, axis=0))


# --------------------------------------------------------------------------
# Means and proportions
# --------------------------------------------------------------------------
def wmean(df: pd.DataFrame, var: str, des: Design) -> dict:
    """Weighted mean (proportion for 0/1) with BRR standard error."""
    x = df[var].to_numpy(dtype=float)
    ok = ~np.isnan(x)
    W = des.W(df)[ok]
    x = x[ok]
    n = int(ok.sum())
    if n == 0:
        return {"est": np.nan, "se": np.nan, "n": 0}
    sw = W.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        m = (W * x[:, None]).sum(axis=0) / sw
    se = des.se(m[:1], m[1:, None])[0]
    return {"est": m[0], "se": se, "n": n}


def wmean_diff(df: pd.DataFrame, var: str, group: str, des: Design) -> dict:
    """Difference in means of var between group == 1 and group == 0 with BRR SE."""
    sub = df[df[group].notna() & df[var].notna()]
    x = sub[var].to_numpy(float)
    g = sub[group].to_numpy(float) == 1
    W = des.W(sub)
    def m(mask):
        sw = W[mask].sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            return (W[mask] * x[mask, None]).sum(axis=0) / sw
    d = m(g) - m(~g)
    se = des.se(d[:1], d[1:, None])[0]
    return {"est": d[0], "se": se, "n1": int(g.sum()), "n0": int((~g).sum())}


# System averages: name -> systems excluded from that average. Set by the pipeline:
# AVERAGE excludes systems rated "insufficient" (analysis.main_exclude_insufficient), AVERAGE_ALL uses all.
AVERAGES: dict[str, list[str]] = {"AVERAGE": []}


def by_country(df: pd.DataFrame, country: str, fn, add_average: bool = True,
               min_n: int = 30) -> pd.DataFrame:
    """Apply fn(df_c) -> dict to every system and append the TALIS SS averages."""
    rows = []
    for c, sub in df.groupby(country, sort=True):
        r = fn(sub)
        r[country] = c
        rows.append(r)
    out = pd.DataFrame(rows)
    if add_average and len(out):
        avgs = []
        for name, excl in AVERAGES.items():
            valid = out.dropna(subset=["est"])
            valid = valid[~valid[country].isin(excl)]
            if valid.empty:
                continue
            avg = {country: name, "est": valid["est"].mean(),
                   "se": np.sqrt((valid["se"] ** 2).sum()) / len(valid)}
            for col in out.columns:
                if col.startswith("n") and col not in avg:
                    avg[col] = valid[col].sum()
            avgs.append(avg)
        out = pd.concat([out, pd.DataFrame(avgs)], ignore_index=True)
    out["z"] = out["est"] / out["se"]
    out["p"] = 2 * stats.norm.sf(np.abs(out["z"]))
    out["lo"] = out["est"] - 1.96 * out["se"]
    out["hi"] = out["est"] + 1.96 * out["se"]
    ncol = "n" if "n" in out.columns else None
    if ncol:
        out["flag_small_n"] = out[ncol] < min_n
    return out


# --------------------------------------------------------------------------
# Senate weights: every system contributes equally to pooled models
# --------------------------------------------------------------------------
def senate_weights(df: pd.DataFrame, country: str, des: Design, total: float = 1000.0) -> pd.DataFrame:
    df = df.copy()
    for w in [des.weight] + des.reps:
        s = df.groupby(country)[w].transform("sum")
        df[w] = df[w] / s * total
    return df


# --------------------------------------------------------------------------
# Regression with BRR
# --------------------------------------------------------------------------
def _wls(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    sw = np.sqrt(w)
    beta, *_ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
    return beta


def _wlogit(X: np.ndarray, y: np.ndarray, w: np.ndarray, start=None,
            maxit: int = 100, tol: float = 1e-7) -> np.ndarray:
    """Weighted logistic regression (IRLS)."""
    beta = np.zeros(X.shape[1]) if start is None else start.copy()
    for _ in range(maxit):
        eta = np.clip(X @ beta, -30, 30)
        mu = 1.0 / (1.0 + np.exp(-eta))
        v = np.clip(mu * (1 - mu), 1e-10, None)
        z = eta + (y - mu) / v
        new = _wls(X, z, w * v)
        if np.max(np.abs(new - beta)) < tol:
            beta = new
            break
        beta = new
    else:
        warnings.warn("IRLS did not converge within maxit iterations")
    return beta


def design_matrix(df: pd.DataFrame, terms: list[str], categorical: list[str],
                  fe: str | None) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Build X; categorical terms become dummies (first category is the reference);
    fe adds system fixed effects. Returns X, names and the complete-case mask."""
    cols = list(dict.fromkeys(terms + ([fe] if fe else [])))
    sub = df[cols]
    ok = sub.notna().all(axis=1).to_numpy()
    sub = sub[ok]
    parts = [pd.Series(1.0, index=sub.index, name="const")]
    for t in terms:
        if t in categorical:
            parts.append(pd.get_dummies(sub[t].astype("category"), prefix=t,
                                        drop_first=True, dtype=float))
        else:
            parts.append(sub[t].astype(float))
    if fe:
        parts.append(pd.get_dummies(sub[fe].astype("category"), prefix="fe",
                                    drop_first=True, dtype=float))
    X = pd.concat(parts, axis=1)
    X = X.loc[:, X.std(ddof=0).gt(0) | (X.columns == "const")]
    return X.to_numpy(float), list(X.columns), ok


def brr_regression(df: pd.DataFrame, y: str, terms: list[str], des: Design,
                   family: str = "gaussian", categorical: list[str] | None = None,
                   fe: str | None = None, senate: str | None = None,
                   senate_total: float = 1000.0, variance: str = "joint") -> pd.DataFrame:
    """Linear or logistic regression; BRR SE by re-estimation on every replicate.

    senate: grouping variable (system). The final and every replicate weight are rescaled so that
    each system has the same total weight *within the estimation sample* (complete cases of this
    model), so that systems with more item non-response are not down-weighted in pooled models.

    variance: "joint" (default) applies replicate g to every system at once; "by_system" applies
    replicate g to one system at a time while the other systems keep their final weights, so
    that the replicates of independent national samples are not combined (sensitivity R11).
    With "by_system" the stored replicates have S x G rows and the same Fay factor applies."""
    categorical = categorical or []
    X, names, ok = design_matrix(df, [y] + terms, categorical, fe)
    # the first column after const is y: remove it from X
    yi = names.index(y)
    yv = X[:, yi]
    X = np.delete(X, yi, axis=1)
    names = names[:yi] + names[yi + 1:]
    W = des.W(df)[ok]
    if senate:
        grp = df[senate].to_numpy()[ok]
        for gv in pd.unique(grp):
            m = grp == gv
            W[m] = W[m] / W[m].sum(axis=0) * senate_total
    fit = _wls if family == "gaussian" else _wlogit
    b0 = fit(X, yv, W[:, 0])
    def _fit_w(w):
        return _wls(X, yv, w) if family == "gaussian" else _wlogit(X, yv, w, start=b0)

    if variance == "joint":
        reps = np.empty((des.G, len(b0)))
        for g in range(des.G):
            reps[g] = _fit_w(W[:, g + 1])
    elif variance == "by_system":
        if not senate:
            raise ValueError("variance='by_system' needs the system variable (senate)")
        rl = []
        for gv in pd.unique(grp):
            m = grp == gv
            for g in range(des.G):
                w = W[:, 0].copy()
                w[m] = W[m, g + 1]
                rl.append(_fit_w(w))
        reps = np.vstack(rl)
    else:
        raise ValueError(f"unknown variance {variance!r}")
    se = des.se(b0, reps)
    res = pd.DataFrame({"term": names, "coef": b0, "se": se})
    res["z"] = res["coef"] / res["se"]
    res["p"] = 2 * stats.norm.sf(np.abs(res["z"]))
    res["lo"] = res["coef"] - 1.96 * res["se"]
    res["hi"] = res["coef"] + 1.96 * res["se"]
    if family == "binomial":
        res["or"] = np.exp(res["coef"])
        res["or_lo"] = np.exp(res["lo"])
        res["or_hi"] = np.exp(res["hi"])
    res.attrs["n"] = int(ok.sum())
    res.attrs["reps"] = reps
    res.attrs["design"] = des
    res.attrs["family"] = family
    if family == "gaussian":
        w = W[:, 0]
        resid = yv - X @ b0
        ybar = np.average(yv, weights=w)
        res.attrs["r2"] = 1 - np.sum(w * resid ** 2) / np.sum(w * (yv - ybar) ** 2)
    return res


def bh_fdr(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjustment (q-values)."""
    p = np.asarray(p, float)
    q = np.full_like(p, np.nan)
    m = ~np.isnan(p)
    pv = p[m]
    n = len(pv)
    if n == 0:
        return q
    order = np.argsort(pv)
    ranked = pv[order] * n / np.arange(1, n + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(ranked, 1.0)
    q[m] = out
    return q


def contrast(res: pd.DataFrame, a: str, b: str) -> dict:
    """Difference of coefficients a − b with BRR SE (stored replicates)."""
    terms = list(res["term"])
    if a not in terms:
        return {"est": np.nan, "se": np.nan, "p": np.nan, "note": f"{a} not estimated"}
    des: Design = res.attrs["design"]
    reps = res.attrs["reps"]
    ia = terms.index(a)
    if b in terms:
        ib = terms.index(b)
        est = res["coef"].iloc[ia] - res["coef"].iloc[ib]
        d = reps[:, ia] - reps[:, ib]
        note = ""
    else:
        # b is the reference category: the contrast equals coefficient a
        est = res["coef"].iloc[ia]
        d = reps[:, ia]
        note = f"{b} is the reference category"
    se = np.sqrt(des.factor * np.sum((d - est) ** 2))
    return {"est": est, "se": se, "p": 2 * stats.norm.sf(abs(est / se)), "note": note}

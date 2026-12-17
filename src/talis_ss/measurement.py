"""Part 6. Measurement invariance of the multi-item outcomes across education systems.

One-factor multi-group confirmatory factor analysis (maximum likelihood on the weighted means
and covariances of each system, items treated as continuous) for
- general self-efficacy: the ten items of the OECD scale S2SELF (SS2G24A-J);
- numeracy practice: the six items SS2G30A-F of the index used in this study.

Three nested levels:
- configural: loadings, intercepts and residual variances free in every system
  (factor variance 1 and mean 0 in every system);
- metric: loadings equal across systems (factor variance free except in the first system);
- scalar: loadings and intercepts equal (factor means free except in the first system).

Fit is summarised with chi-square, CFI and RMSEA (multi-group RMSEA multiplied by sqrt(G), as in
lavaan); changes are judged with the usual criteria of Chen (2007): a drop in CFI of more than
0.010 together with an increase in RMSEA of more than 0.015 indicates non-invariance. With items
on 4- and 5-point scales the ML estimates are an approximation to an ordinal model.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats

from .config import Config

SCALES = {
    "General self-efficacy (S2SELF, 10 items)": ([f"ss2g24{c}" for c in "abcdefghij"], [1, 2, 3, 4]),
    "Numeracy practice (6 items)": ([f"ss2g30{c}" for c in "abcdef"], [1, 2, 3, 4, 5]),
}


def group_stats(df: pd.DataFrame, items: list[str], valid: list[int], group: str,
                weight: str) -> list[dict]:
    """Weighted mean vector and covariance matrix (listwise complete cases) per group."""
    out = []
    for g, sub in df.groupby(group, sort=True):
        x = sub[items].apply(pd.to_numeric, errors="coerce")
        x = x.where(x.isin(valid)).dropna()
        w = sub.loc[x.index, weight].to_numpy(float)
        w = w / w.sum()
        X = x.to_numpy(float)
        m = w @ X
        C = (X - m).T @ ((X - m) * w[:, None])
        out.append({"group": g, "n": len(X), "m": m, "S": C})
    return out


class MGCFA:
    """One-factor multi-group CFA by maximum likelihood with an analytic gradient."""

    def __init__(self, gs: list[dict], level: str):
        self.gs, self.level = gs, level
        self.G, self.p = len(gs), len(gs[0]["m"])
        self.N = sum(g["n"] for g in gs)
        G, p = self.G, self.p
        lam_n = p if level != "configural" else G * p
        nu_n = p if level == "scalar" else G * p
        self.sizes = {"lam": lam_n, "nu": nu_n, "logth": G * p,
                      "logpsi": 0 if level == "configural" else G - 1,
                      "alpha": G - 1 if level == "scalar" else 0}

    # parameter vector <-> group parameters
    def unpack(self, v):
        G, p, out, i = self.G, self.p, {}, 0
        for k, n in self.sizes.items():
            out[k] = v[i:i + n]
            i += n
        lam = np.tile(out["lam"], (G, 1)) if self.level != "configural" else out["lam"].reshape(G, p)
        nu = np.tile(out["nu"], (G, 1)) if self.level == "scalar" else out["nu"].reshape(G, p)
        th = np.exp(out["logth"].reshape(G, p))
        psi = np.ones(G)
        if self.sizes["logpsi"]:
            psi[1:] = np.exp(out["logpsi"])
        alpha = np.zeros(G)
        if self.sizes["alpha"]:
            alpha[1:] = out["alpha"]
        return lam, nu, th, psi, alpha

    def start(self):
        G, p = self.G, self.p
        lam = np.array([np.sqrt(np.clip(np.diag(g["S"]), 1e-6, None)) * 0.7 for g in self.gs])
        nu = np.array([g["m"] for g in self.gs])
        th = np.log(np.array([np.clip(np.diag(g["S"]), 1e-6, None) * 0.5 for g in self.gs]))
        parts = [lam.mean(0) if self.level != "configural" else lam.ravel(),
                 nu.mean(0) if self.level == "scalar" else nu.ravel(), th.ravel()]
        if self.sizes["logpsi"]:
            parts.append(np.zeros(G - 1))
        if self.sizes["alpha"]:
            parts.append(np.zeros(G - 1))
        return np.concatenate(parts)

    def fg(self, v):
        """Objective sum_g n_g F_g / N and its gradient."""
        G, p = self.G, self.p
        lam, nu, th, psi, alpha = self.unpack(v)
        f = 0.0
        g_lam, g_nu = np.zeros((G, p)), np.zeros((G, p))
        g_th, g_psi, g_alpha = np.zeros((G, p)), np.zeros(G), np.zeros(G)
        for k, gr in enumerate(self.gs):
            Sig = psi[k] * np.outer(lam[k], lam[k]) + np.diag(th[k])
            mu = nu[k] + lam[k] * alpha[k]
            try:
                L = np.linalg.cholesky(Sig)
            except np.linalg.LinAlgError:
                return 1e10, np.zeros_like(v)
            Si = np.linalg.inv(Sig)
            d = gr["m"] - mu
            ldS = 2 * np.log(np.diag(L)).sum()
            ldSam = np.linalg.slogdet(gr["S"])[1]
            Fk = ldS + np.trace(gr["S"] @ Si) - ldSam - p + d @ Si @ d
            wk = gr["n"] / self.N
            f += wk * Fk
            GS = Si - Si @ (gr["S"] + np.outer(d, d)) @ Si
            gmu = -2 * Si @ d
            g_lam[k] = wk * (2 * psi[k] * GS @ lam[k] + alpha[k] * gmu)
            g_psi[k] = wk * (lam[k] @ GS @ lam[k]) * psi[k]       # d/d log psi
            g_th[k] = wk * np.diag(GS) * th[k]                    # d/d log theta
            g_nu[k] = wk * gmu
            g_alpha[k] = wk * (lam[k] @ gmu)
        grad = [g_lam.sum(0) if self.level != "configural" else g_lam.ravel(),
                g_nu.sum(0) if self.level == "scalar" else g_nu.ravel(), g_th.ravel()]
        if self.sizes["logpsi"]:
            grad.append(g_psi[1:])
        if self.sizes["alpha"]:
            grad.append(g_alpha[1:])
        return f, np.concatenate(grad)

    def fit(self, start=None):
        x0 = self.start() if start is None else start
        r = optimize.minimize(self.fg, x0, jac=True, method="L-BFGS-B",
                              options={"maxiter": 20000, "maxfun": 40000, "ftol": 1e-14, "gtol": 1e-9})
        self.res = r
        p, G = self.p, self.G
        k = len(r.x)
        df = G * p * (p + 3) // 2 - k
        chi2 = self.N * r.fun
        # independence baseline: free means and variances, zero covariances
        chi2_b = sum(g["n"] * (np.log(np.diag(g["S"])).sum() - np.linalg.slogdet(g["S"])[1]) for g in self.gs)
        df_b = G * p * (p - 1) // 2
        cfi = 1 - max(chi2 - df, 0) / max(chi2_b - df_b, chi2 - df, 1e-12)
        rmsea = np.sqrt(G) * np.sqrt(max(chi2 - df, 0) / (df * self.N)) if df > 0 else np.nan
        return {"level": self.level, "chi2": chi2, "df": df, "p": stats.chi2.sf(chi2, df),
                "cfi": cfi, "rmsea": rmsea, "converged": bool(r.success), "n": self.N, "groups": G}


def standardized_loadings(model: MGCFA) -> pd.DataFrame:
    lam, nu, th, psi, alpha = model.unpack(model.res.x)
    rows = []
    for k, g in enumerate(model.gs):
        sl = lam[k] * np.sqrt(psi[k]) / np.sqrt(psi[k] * lam[k] ** 2 + th[k])
        rows.append({"group": g["group"], **{f"item{j + 1}": v for j, v in enumerate(sl)},
                     "min": sl.min(), "max": sl.max()})
    return pd.DataFrame(rows)


def run(df_main: pd.DataFrame, cfg: Config, outdir: Path) -> dict[str, pd.DataFrame]:
    outdir.mkdir(parents=True, exist_ok=True)
    cv, w = cfg.design["country_var"], cfg.design["staff_weight"]
    fits, loads = [], []
    for lab, (items, valid) in SCALES.items():
        gs = group_stats(df_main, items, valid, cv, w)
        prev, start = None, None
        for level in ("configural", "metric", "scalar"):
            m = MGCFA(gs, level)
            r = m.fit()
            r["scale"] = lab
            if prev:
                r["delta_cfi"] = r["cfi"] - prev["cfi"]
                r["delta_rmsea"] = r["rmsea"] - prev["rmsea"]
            fits.append(r)
            prev = r
            if level == "configural":
                sl = standardized_loadings(m)
                sl.insert(0, "scale", lab)
                loads.append(sl)
    fits = pd.DataFrame(fits)[["scale", "level", "n", "groups", "chi2", "df", "p", "cfi", "rmsea",
                               "delta_cfi", "delta_rmsea", "converged"]]
    loads = pd.concat(loads, ignore_index=True)
    fits.to_csv(outdir / "invariance_fit.csv", index=False)
    loads.to_csv(outdir / "invariance_configural_loadings.csv", index=False)
    return {"fit": fits, "loadings": loads}

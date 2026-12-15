"""Synthetic data in the TALIS Starting Strong 2024 layout, for code testing ONLY.
Results on these data have no substantive meaning."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Config

N_REPS = 92


def _fay_reps(w: np.ndarray, zone: np.ndarray, unit: np.ndarray, rng, G: int, k: float) -> np.ndarray:
    """Fay replicate weights: in every zone one half ×(2−k), the other ×k."""
    H = zone.max() + 1
    had = rng.choice([-1, 1], size=(G, H))
    reps = np.empty((len(w), G))
    for g in range(G):
        sign = had[g, zone] * np.where(unit % 2 == 0, 1, -1)
        reps[:, g] = w * np.where(sign > 0, 2 - k, k)
    return reps


def generate(cfg: Config, n_centres: int = 24, staff_per_centre: int = 7,
             seed: int = 1) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    d = cfg.design
    k = d["fay_k"]
    doms = cfg["domains"]
    cod = cfg["coding"]
    countries = list(cfg["countries"]) + ["XA1", "XA2"]  # two systems with ISCED 01 only
    staff_rows, leader_rows = [], []
    for ci, c in enumerate(countries):
        level = 1 if c.startswith("XA") else d["level_value_preprimary"]
        base = rng.normal(0, 0.6, size=3)  # system-level shifts in preparation
        for j in range(n_centres):
            cid = 1000 * (ci + 1) + j
            l_lack = rng.integers(1, 5)
            leader_rows.append({d["country_var"]: c, d["centre_var"]: cid, d["level_var"]: level,
                                cfg["leader_vars"]["eco_activities"]: rng.integers(1, 5),
                                cfg["leader_vars"]["outdoor"]: rng.integers(1, 5),
                                cfg["leader_vars"]["lack_digital"]: l_lack,
                                cfg["leader_vars"]["lack_internet"]: rng.integers(1, 5),
                                d["leader_weight"]: rng.uniform(5, 40)})
            cw = rng.uniform(5, 40)
            for s in range(rng.integers(staff_per_centre - 3, staff_per_centre + 4)):
                r: dict = {d["country_var"]: c, d["centre_var"]: cid,
                           d["staff_id_var"]: cid * 100 + s, d["level_var"]: level,
                           d["staff_weight"]: cw * rng.uniform(0.8, 1.2), "_zone": j // 2,
                           d.get("adjudication_var", "adj"): 3,
                           "_unit": j}
                edu = rng.integers(3, 8)
                exp = rng.gamma(2.5, 5)
                p_eco = 1 / (1 + np.exp(-(0.6 + base[0])))
                p_dig = 1 / (1 + np.exp(-(-0.6 + base[1] + 0.2 * (edu - 5))))
                p_con = 1 / (1 + np.exp(-(1.5 + base[2])))
                pre = {"eco": rng.random() < p_eco, "digital": rng.random() < p_dig}
                sub_pre = [rng.random() < p_con * f for f in (1.0, 0.95, 0.85, 0.9)]
                for v, dom in zip(("eco", "digital"), ("eco", "digital")):
                    r[doms[dom]["pre"][0]] = 1 if pre[v] else 2
                    r[doms[dom]["pd"][0]] = 1 if rng.random() < 0.35 + 0.15 * pre[v] else 2
                    p_need = 0.55 - 0.15 * pre[v] + (0.15 if dom == "digital" else 0)
                    r[doms[dom]["need"][0]] = rng.integers(3, 5) if rng.random() < p_need else rng.integers(1, 3)
                for i, it in enumerate(doms["content"]["pre"]):
                    r[it] = 1 if sub_pre[i] else 2
                for it in doms["content"]["pd"]:
                    r[it] = 1 if rng.random() < 0.4 else 2
                for it in doms["content"]["need"]:
                    r[it] = rng.integers(3, 5) if rng.random() < 0.3 else rng.integers(1, 3)
                pre_content = any(sub_pre)
                lat = 0.20 * pre["eco"] + 0.15 * pre["digital"] + 0.25 * pre_content \
                      + 0.1 * (pre["eco"] and pre["digital"] and pre_content) \
                      + 0.01 * exp + rng.normal(0, 1)
                for it in cfg["outcomes"]["self_efficacy"]["items"]:
                    r[it] = int(np.clip(np.round(2.8 + 0.5 * lat + rng.normal(0, 0.5)), 1, 4))
                for it in cfg["outcomes"]["math_practice"]["items"]:
                    r[it] = int(np.clip(np.round(2.8 + 0.5 * lat + rng.normal(0, 0.8)), 1, 5))
                for it in [v for v in cfg.raw.get("pd_barriers", {}).values() if isinstance(v, str)]:
                    r[it] = int(rng.integers(1, 5))
                for key, cov in cfg["covariates"].items():
                    if key == "education":
                        r[cov["var"]] = min(3, max(1, edu - 3))
                    elif key == "experience":
                        r[cov["var"]] = 1 if exp < 4 else 2
                    elif cov["type"] == "numeric":
                        r[cov["var"]] = round(exp, 0)
                    else:
                        r[cov["var"]] = rng.choice([1, 2], p=[0.65, 0.35])
                staff_rows.append(r)
    staff = pd.DataFrame(staff_rows)
    # missing-value codes (~4%)
    numeric = {c["var"] for c in cfg["covariates"].values() if c["type"] == "numeric"}
    meta = {d[k] for k in ("country_var", "centre_var", "staff_id_var", "level_var", "staff_weight")}
    meta |= {d.get("adjudication_var", "adj"), "_zone", "_unit"}
    items = [c for c in staff.columns if c not in meta]
    mask = rng.random((len(staff), len(items))) < 0.04
    vals = staff[items].to_numpy(float, copy=True)
    for j, it in enumerate(items):
        vals[mask[:, j], j] = 9999 if it in numeric else 9
    staff[items] = vals
    # replicate weights within every system
    rep_names = [f"{d['staff_rep_prefix']}{g + 1}" for g in range(N_REPS)]
    reps = np.empty((len(staff), N_REPS))
    for c, idx in staff.groupby(d["country_var"]).indices.items():
        sub = staff.iloc[idx]
        reps[idx] = _fay_reps(sub[d["staff_weight"]].to_numpy(), sub["_zone"].to_numpy(),
                              sub["_unit"].to_numpy(), rng, N_REPS, k)
    staff = pd.concat([staff.drop(columns=["_zone", "_unit"]),
                       pd.DataFrame(reps, columns=rep_names)], axis=1)
    leaders = pd.DataFrame(leader_rows)
    lw = leaders[d["leader_weight"]].to_numpy()
    for g in range(N_REPS):
        leaders[f"{d['leader_rep_prefix']}{g + 1}"] = lw * rng.choice([2 - k, k], size=len(lw))
    return staff, leaders

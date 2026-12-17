"""Tests of the replicate-weight estimators, recoding and an end-to-end run on synthetic data."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from talis_ss import pipeline, recode, synthetic  # noqa: E402
from talis_ss.config import Config  # noqa: E402
from talis_ss.survey import Design, bh_fdr, brr_regression, wmean  # noqa: E402


def _toy(n=400, G=8, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"x": rng.normal(size=n), "w": rng.uniform(1, 3, n)})
    df["y"] = 1 + 2 * df["x"] + rng.normal(size=n)
    for g in range(G):
        df[f"r{g + 1}"] = df["w"] * rng.choice([1.5, 0.5], n)
    return df, Design("w", [f"r{g + 1}" for g in range(G)], 0.5)


def test_wmean_point_estimate_matches_numpy():
    df, des = _toy()
    r = wmean(df, "x", des)
    assert r["est"] == pytest.approx(np.average(df["x"], weights=df["w"]))
    assert r["se"] > 0 and r["n"] == len(df)


def test_fay_variance_formula():
    df, des = _toy()
    r = wmean(df, "x", des)
    reps = [np.average(df["x"], weights=df[c]) for c in des.reps]
    manual = np.sqrt(sum((t - r["est"]) ** 2 for t in reps) / (des.G * 0.25))
    assert r["se"] == pytest.approx(manual)


def test_identical_replicates_give_zero_se():
    df, des = _toy()
    for c in des.reps:
        df[c] = df["w"]
    assert wmean(df, "x", des)["se"] == pytest.approx(0)


def test_wls_matches_statsmodels():
    import statsmodels.api as sm
    df, des = _toy()
    r = brr_regression(df, "y", ["x"], des).set_index("term")
    ref = sm.WLS(df["y"], sm.add_constant(df["x"]), weights=df["w"]).fit()
    assert r.loc["x", "coef"] == pytest.approx(ref.params["x"])


def test_logit_matches_statsmodels():
    import statsmodels.api as sm
    df, des = _toy()
    df["b"] = (df["y"] > 1).astype(float)
    r = brr_regression(df, "b", ["x"], des, family="binomial").set_index("term")
    ref = sm.GLM(df["b"], sm.add_constant(df["x"]), family=sm.families.Binomial(),
                 freq_weights=df["w"]).fit()
    assert r.loc["x", "coef"] == pytest.approx(ref.params["x"], rel=1e-5)


def test_bh_fdr_monotone():
    q = bh_fdr(np.array([0.01, 0.04, 0.03, 0.5]))
    assert np.all(q >= np.array([0.01, 0.04, 0.03, 0.5]) - 1e-12)
    assert q[0] == pytest.approx(0.04)


def test_missing_and_logical_na_codes():
    cfg = Config.load(ROOT / "artifacts" / "configs" / "analysis.yaml")
    staff, _ = synthetic.generate(cfg, n_centres=4, staff_per_centre=5)
    pre = cfg["domains"]["eco"]["pre"][0]
    staff[pre] = 1
    staff.loc[staff.index[0], pre] = 6   # no preparation programme
    staff.loc[staff.index[1], pre] = 9   # omitted
    sv = cfg["outcomes"]["self_efficacy"]["scale_var"]
    staff[sv] = 10.0
    staff.loc[staff.index[2], sv] = 9999
    out = recode.build(staff, cfg)
    assert out["pre_eco"].iloc[0] == 0
    assert np.isnan(out["pre_eco"].iloc[1])
    assert np.isnan(out["se_raw"].iloc[2]) and out["se_raw"].iloc[3] == 10.0
    cfg.raw["coding"]["logical_na_as_no"] = False
    assert np.isnan(recode.build(staff, cfg)["pre_eco"].iloc[0])


def test_pipeline_runs_on_synthetic(tmp_path):
    cfg = Config.load(ROOT / "artifacts" / "configs" / "analysis.yaml")
    for k in ("output_dir", "figures_dir", "interim_dir"):
        cfg.raw["paths"][k] = str(tmp_path / k)
    cfg.raw["analysis"]["run_country_models"] = False
    staff, leaders = synthetic.generate(cfg, n_centres=10, staff_per_centre=6)
    res = pipeline.run(cfg, staff, leaders, ("quality", "descriptives", "models"))
    avg = res["desc"]["shares"].query("cntry == 'AVERAGE' and stage == 'pre'")
    assert avg["est"].between(0, 1).all()
    assert (tmp_path / "figures_dir" / "4_preparation_development_and_needs_by_system.png").exists()
    pooled = res["models"]["pooled"]
    assert {"Digital self-efficacy (z)", "High digital self-efficacy (LPM)"} <= set(pooled["outcome"])


def test_numeracy_index_and_digital_indicators():
    cfg = Config.load(ROOT / "artifacts" / "configs" / "analysis.yaml")
    staff, _ = synthetic.generate(cfg, n_centres=4, staff_per_centre=5)
    items = cfg["outcomes"]["math_practice"]["items"]
    assert len(items) == 6
    staff[items] = 3
    staff.loc[staff.index[0], items[:3]] = 9        # 3 of 6 answered -> below min_items (4)
    staff.loc[staff.index[1], items[:2]] = [5, 1]   # 6 answered, mean stays 3
    dse = cfg["outcomes"]["digital_self_efficacy"]["items"][0]
    staff[dse] = [2, 3, 4, 9] * (len(staff) // 4) + [2] * (len(staff) % 4)
    bar = cfg["pd_barriers"]["digital_skills"]
    staff[bar] = 3
    staff.loc[staff.index[0], bar] = 2
    out = recode.build(staff, cfg)
    assert np.isnan(out["math_raw"].iloc[0]) and out["math_raw"].iloc[1] == 3
    assert out["math3_raw"].iloc[0] == 3   # 2 of 3 items present in the three-item index
    assert list(out["dse_high"].iloc[:4].fillna(-1)) == [0, 1, 1, -1]
    assert out["bar_digital_skills"].iloc[0] == 0 and out["bar_digital_skills"].iloc[1] == 1


# --------------------------------------------------------------------------
# By-system replicate variance, strict SE, convergence, profiles, invariance
# --------------------------------------------------------------------------
def _toy_systems(n=600, G=8, S=3, seed=1):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"x": rng.normal(size=n), "w": rng.uniform(1, 3, n),
                       "sys": rng.integers(0, S, n)})
    df["y"] = 1 + 0.5 * df["x"] + 0.3 * df["sys"] + rng.normal(size=n)
    for g in range(G):
        df[f"r{g + 1}"] = df["w"] * rng.choice([1.5, 0.5], n)
    return df, Design("w", [f"r{g + 1}" for g in range(G)], 0.5)


def test_by_system_equals_joint_for_one_system():
    df, des = _toy()
    df["sys"] = 0
    j = brr_regression(df, "y", ["x"], des, fe="sys", senate="sys", variance="joint")
    b = brr_regression(df, "y", ["x"], des, fe="sys", senate="sys", variance="by_system")
    assert b.set_index("term").loc["x", "se"] == pytest.approx(j.set_index("term").loc["x", "se"])


def test_by_system_variance_formula():
    from talis_ss.survey import _wls
    df, des = _toy_systems()
    r = brr_regression(df, "y", ["x"], des, fe="sys", senate="sys", variance="by_system")
    assert r.attrs["reps"].shape[0] == 3 * des.G
    b0 = r.set_index("term").loc["x", "coef"]
    i = list(r["term"]).index("x")
    manual = np.sqrt(des.factor * ((r.attrs["reps"][:, i] - b0) ** 2).sum())
    assert r.set_index("term").loc["x", "se"] == pytest.approx(manual)


def test_default_variance_is_by_system():
    from talis_ss import survey
    df, des = _toy_systems()
    r = brr_regression(df, "y", ["x"], des, fe="sys", senate="sys")
    assert r.attrs["variance"] == survey.DEFAULT_VARIANCE == "by_system"


def test_se_raises_on_missing_replicate():
    des = Design("w", ["r1", "r2"], 0.5)
    with pytest.raises(FloatingPointError):
        des.se(np.array([1.0]), np.array([[1.1], [np.nan]]))


def test_logit_convergence_is_recorded():
    from talis_ss import survey
    df, des = _toy()
    df["b"] = (df["y"] > 1).astype(float)
    df["sys"] = 0
    survey.CONVERGENCE.clear()
    r = brr_regression(df, "b", ["x"], des, family="binomial", fe="sys", senate="sys")
    assert r.attrs["nonconverged"] == (0, 0)
    assert survey.CONVERGENCE[-1]["replicates_not_converged"] == 0


def test_bh_fdr_matches_statsmodels():
    from statsmodels.stats.multitest import multipletests
    p = np.random.default_rng(3).uniform(0, 0.2, 40)
    assert np.allclose(bh_fdr(p), multipletests(p, method="fdr_bh")[1])


def test_profiles_and_counts():
    cfg = Config.load(ROOT / "artifacts" / "configs" / "analysis.yaml")
    staff, _ = synthetic.generate(cfg, n_centres=4, staff_per_centre=5)
    e, d, c = (cfg["domains"][k]["pre"][0] for k in ("eco", "digital", "content"))
    staff[[e, d, c]] = [1, 2, 1]
    staff.loc[staff.index[0], [e, d, c]] = [1, 1, 1]
    staff.loc[staff.index[1], [e, d, c]] = [2, 2, 6]
    out = recode.build(staff, cfg)
    assert out["pre_profile"].iloc[0] == "E+D+C" and out["pre_all3"].iloc[0] == 1
    assert out["pre_profile"].iloc[1] == "none" and out["pre_n"].iloc[1] == 0
    assert out["pre_profile"].iloc[2] == "E+C" and out["pre_n"].iloc[2] == 2


def test_mgcfa_recovers_invariant_model():
    from talis_ss import measurement
    rng = np.random.default_rng(5)
    lam = np.array([0.8, 0.7, 0.6, 0.9])
    rows = []
    for g in range(3):
        eta = rng.normal(0.3 * g, 1, 2000)
        X = 2 + eta[:, None] * lam + rng.normal(0, 0.6, (2000, 4))
        rows.append(pd.DataFrame(X, columns=list("abcd")).assign(g=g, w=1.0))
    df = pd.concat(rows, ignore_index=True)
    gs = []
    for g, sub in df.groupby("g"):
        X = sub[list("abcd")].to_numpy()
        gs.append({"group": g, "n": len(X), "m": X.mean(0), "S": np.cov(X.T, bias=True)})
    fits = {lv: measurement.MGCFA(gs, lv).fit() for lv in ("configural", "metric", "scalar")}
    assert all(f["converged"] for f in fits.values())
    assert fits["scalar"]["cfi"] > 0.99 and fits["scalar"]["rmsea"] < 0.03
    assert fits["configural"]["df"] == 3 * 2 and fits["metric"]["df"] == 6 + (3 - 1) * 4 - 2

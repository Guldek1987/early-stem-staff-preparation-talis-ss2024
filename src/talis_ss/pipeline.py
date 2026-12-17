"""Full run: data quality -> descriptives -> models -> robustness -> tables and figures."""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import descriptives, figures, io, models, publication, quality, recode, robustness, survey
from .config import Config
from .survey import Design, rep_cols

log = logging.getLogger("talis_ss")


@dataclass
class Prepared:
    """Everything the analysis steps need, built once by prepare()."""
    staff_all: pd.DataFrame          # full staff file (all systems, both populations)
    leaders: pd.DataFrame | None     # full leader file
    staff: pd.DataFrame              # ISCED 02 staff of the listed systems, leader data merged
    df: pd.DataFrame                 # staff + analytic variables, all listed systems
    df_main: pd.DataFrame            # main analysis sample (without "insufficient" systems)
    des: Design
    insufficient: list[str] = field(default_factory=list)


def prepare(cfg: Config, staff_all: pd.DataFrame | None = None,
            leaders: pd.DataFrame | None = None) -> Prepared:
    np.random.seed(cfg["analysis"]["random_seed"])
    d = cfg.design
    todo = cfg.unresolved()
    if todo:
        log.warning("Unmapped variables (%d): %s", len(todo), ", ".join(todo[:8]))
    if staff_all is None:
        staff_all = io.load_staff(cfg)
    if leaders is None and cfg.path("leader_file").exists():
        leaders = io.load_leaders(cfg)

    staff = io.filter_preprimary(staff_all, cfg)
    if leaders is not None:
        staff = io.merge_leader(staff, leaders, cfg)
    des = Design(d["staff_weight"], rep_cols(staff, d["staff_rep_prefix"]), d["fay_k"])
    survey.DEFAULT_VARIANCE = cfg["analysis"].get("variance", "by_system")

    # Systems with adjudication rating "insufficient" (0) are kept out of the average, as in OECD
    # reporting. The main analysis (average, pooled models) excludes them; R6 uses all systems.
    cv = d["country_var"]
    n_all = staff[cv].nunique()
    survey.AVERAGES.clear()
    survey.AVERAGES["AVERAGE"] = []
    cfg.raw["_avg_labels"] = {"AVERAGE": f"TALIS SS average ({n_all} systems)"}
    cfg.raw["_insufficient"] = []
    insuff: list[str] = []
    adj = d.get("adjudication_var")
    if adj and adj in staff.columns and cfg["analysis"].get("main_exclude_insufficient", True):
        insuff = sorted(staff.loc[staff[adj] == 0, cv].unique())
    if insuff:
        k = n_all - len(insuff)
        survey.AVERAGES["AVERAGE"] = insuff
        survey.AVERAGES["AVERAGE_ALL"] = []
        cfg.raw["_avg_labels"] = {"AVERAGE": f"TALIS SS average ({k} systems)",
                                  "AVERAGE_ALL": f"Average of all {n_all} systems"}
        cfg.raw["_insufficient"] = insuff
        log.info("Adjudication insufficient: %s - outside the main average and pooled models",
                 ", ".join(insuff))
    df = recode.build(staff, cfg, z_exclude=insuff)
    df_main = df[~df[cv].isin(insuff)]
    return Prepared(staff_all, leaders, staff, df, df_main, des, insuff)


def run(cfg: Config, staff_all: pd.DataFrame | None = None,
        leaders: pd.DataFrame | None = None, steps: tuple[str, ...] = ("all",)) -> dict:
    t0 = time.time()
    P = prepare(cfg, staff_all, leaders)
    out = cfg.out
    cv = cfg.design["country_var"]
    interim = cfg.path("interim_dir")
    interim.mkdir(parents=True, exist_ok=True)
    P.df.to_csv(interim / "analytic_sample.csv.gz", index=False)

    want = lambda s: "all" in steps or s in steps  # noqa: E731
    res: dict = {}
    if want("quality"):
        log.info("1/4 Data quality")
        res["quality"] = quality.run(P.staff_all, P.df, P.leaders, cfg, out / "quality")
    if want("descriptives"):
        log.info("2/4 Descriptives")
        res["desc"] = descriptives.run(P.df, cfg, P.des, out / "descriptives")
    if want("models"):
        log.info("3/4 Models")
        res["models"] = models.run(P.df_main, cfg, P.des, out / "models")
    if want("robustness"):
        log.info("4/4 Robustness")
        res["robust"] = robustness.run(P.staff, P.df, cfg, P.des, out / "robustness",
                                       exclude=P.insufficient)
    if "desc" in res and "models" in res:
        figures.run(res["desc"], res["models"], cfg, cfg.path("figures_dir"),
                    quality=res.get("quality"), robust=res.get("robust"))
    if all(k in res for k in ("quality", "desc", "models")):
        publication.run(cfg, out)
    if survey.CONVERGENCE:
        conv = pd.DataFrame(survey.CONVERGENCE)
        (out / "quality").mkdir(parents=True, exist_ok=True)
        conv.to_csv(out / "quality" / "convergence_logit.csv", index=False)
        log.info("Logit fits: %d models, %d replicate fits did not converge",
                 len(conv), int(conv["replicates_not_converged"].sum()))
    meta = {"n_staff": len(P.df), "n_systems": int(P.df[cv].nunique()),
            "n_staff_main": len(P.df_main), "n_systems_main": int(P.df_main[cv].nunique()),
            "excluded_from_main": P.insufficient, "n_replicates": P.des.G, "fay_k": P.des.k,
            "variance_pooled_models": survey.DEFAULT_VARIANCE,
            "unresolved_vars": cfg.unresolved(), "seconds": round(time.time() - t0, 1)}
    (out / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("Done in %.0f s -> %s", meta["seconds"], out)
    return res

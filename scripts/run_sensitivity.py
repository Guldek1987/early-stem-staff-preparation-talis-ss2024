"""Sensitivity analyses R9-R18, R11 for all 79 tests, R12 on its own sample, profile contrasts,
need by preparation and PD, measurement invariance and diagnostics; run after run_analysis.py.

    python scripts/run_sensitivity.py
Outputs: artifacts/tables/sensitivity/
"""
import logging
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from talis_ss import measurement, pipeline, sensitivity  # noqa: E402
from talis_ss.config import Config  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
t0 = time.time()
cfg = Config.load(ROOT / "artifacts" / "configs" / "analysis.yaml")
P = pipeline.prepare(cfg)
sensitivity.run(P, cfg, cfg.out / "sensitivity", cfg.out / "models")
measurement.run(P.df_main, cfg, cfg.out / "sensitivity")
logging.info("Done in %.0f s", time.time() - t0)

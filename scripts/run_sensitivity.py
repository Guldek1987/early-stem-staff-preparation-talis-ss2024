"""Additional sensitivity analyses (R9-R14, R11 for all 79 tests, R12 on its own sample, and diagnostics); run after run_analysis.py.

    python scripts/run_sensitivity.py
Outputs: artifacts/tables/sensitivity/
"""
import logging
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from talis_ss import pipeline, sensitivity  # noqa: E402
from talis_ss.config import Config  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
t0 = time.time()
cfg = Config.load(ROOT / "artifacts" / "configs" / "analysis.yaml")
P = pipeline.prepare(cfg)
sensitivity.run(P, cfg, cfg.out / "sensitivity", cfg.out / "models")
logging.info("Done in %.0f s", time.time() - t0)

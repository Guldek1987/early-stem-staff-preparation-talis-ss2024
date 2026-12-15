"""Run the whole analysis without notebooks.

    python scripts/run_analysis.py                     # real data in data/raw/
    python scripts/run_analysis.py --synthetic         # code check on synthetic data
    python scripts/run_analysis.py --steps quality descriptives
"""
import argparse
import logging
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from talis_ss import pipeline, synthetic  # noqa: E402
from talis_ss.config import Config  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", default=str(ROOT / "artifacts" / "configs" / "analysis.yaml"))
ap.add_argument("--synthetic", action="store_true", help="run on synthetic data (outputs go to a temporary folder)")
ap.add_argument("--steps", nargs="+", default=["all"],
                choices=["all", "quality", "descriptives", "models", "robustness"])
a = ap.parse_args()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
cfg = Config.load(a.config)
if a.synthetic:
    tmp = Path(tempfile.mkdtemp(prefix="talis_synthetic_"))
    for k in ("output_dir", "figures_dir", "interim_dir"):
        cfg.raw["paths"][k] = str(tmp / k)
    staff, leaders = synthetic.generate(cfg, seed=cfg["analysis"]["random_seed"])
    pipeline.run(cfg, staff, leaders, tuple(a.steps))
    print(f"Synthetic outputs: {tmp}")
else:
    pipeline.run(cfg, steps=tuple(a.steps))

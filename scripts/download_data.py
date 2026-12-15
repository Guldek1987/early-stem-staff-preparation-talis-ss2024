"""Download the TALIS Starting Strong 2024 public-use files listed in dataset/dataset_manifest.csv,
verify their SHA-256 values and extract them into data/raw/.

    python scripts/download_data.py
"""
import csv
import hashlib
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    rows = list(csv.DictReader(open(ROOT / "dataset" / "dataset_manifest.csv", encoding="utf-8")))
    ok = True
    for r in rows:
        target = ROOT / r["relative_path"]
        if r["source_url"]:
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                print(f"download {r['source_url']}")
                with urllib.request.urlopen(r["source_url"]) as resp, open(target, "wb") as out:
                    shutil.copyfileobj(resp, out)
            with zipfile.ZipFile(target) as z:
                for member in z.namelist():
                    name = Path(member).name
                    dest = ROOT / ("data/raw/codebook" if name.endswith(".xlsx") else "data/raw") / name
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(member) as src, open(dest, "wb") as out:
                        shutil.copyfileobj(src, out)
    for r in rows:
        target = ROOT / r["relative_path"]
        got = sha256(target) if target.exists() else "missing"
        match = got == r["sha256"]
        ok &= match
        print(f"{'OK ' if match else 'BAD'} {r['relative_path']}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

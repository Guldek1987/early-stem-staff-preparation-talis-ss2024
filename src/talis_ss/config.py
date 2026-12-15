"""Configuration loading."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

DOMAINS = ("eco", "digital", "content")
STAGES = ("pre", "pd", "need")


@dataclass
class Config:
    raw: dict[str, Any]
    root: Path

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        path = Path(path).resolve()
        with open(path, encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)
        # artifacts/configs/analysis.yaml -> repository root
        root = path.parent
        while root != root.parent and not (root / "src" / "talis_ss").exists():
            root = root.parent
        cfg = cls(raw=raw, root=root)
        cfg.lowercase_names()
        return cfg

    # ---- helpers ---------------------------------------------------------
    def __getitem__(self, key: str) -> Any:
        return self.raw[key]

    def path(self, key: str) -> Path:
        p = Path(self.raw["paths"][key])
        return p if p.is_absolute() else self.root / p

    @property
    def design(self) -> dict[str, Any]:
        return self.raw["design"]

    @property
    def out(self) -> Path:
        p = self.path("output_dir")
        p.mkdir(parents=True, exist_ok=True)
        return p

    def lowercase_names(self) -> None:
        """All data variable names are lower-cased."""
        d = self.raw["design"]
        for k, v in list(d.items()):
            if k.endswith(("_var", "_weight", "_prefix")) and isinstance(v, str):
                d[k] = v.lower()
        for dom in self.raw["domains"].values():
            for st in STAGES:
                dom[st] = [v.lower() for v in dom[st]]
        for o in self.raw["outcomes"].values():
            o["items"] = [v.lower() for v in o["items"]]
            if o.get("scale_var"):
                o["scale_var"] = o["scale_var"].lower()
        for c in self.raw["covariates"].values():
            c["var"] = c["var"].lower()
        for k, v in self.raw.get("pd_barriers", {}).items():
            if isinstance(v, str):
                self.raw["pd_barriers"][k] = v.lower()
        for k, v in self.raw["leader_vars"].items():
            if isinstance(v, str):
                self.raw["leader_vars"][k] = v.lower()

    def names(self) -> dict[str, str]:
        """Labels of systems and averages for tables and figures."""
        n = len(self.raw["countries"])
        out = {**self.raw["countries"], "AVERAGE": f"TALIS SS average ({n})"}
        for c in self.raw.get("_insufficient", []):
            out[c] = out[c] + " ‡"   # OECD adjudication "insufficient": outside the main average
        out.update(self.raw.get("_avg_labels", {}))
        return out

    def unresolved(self) -> list[str]:
        """Variables not yet mapped to the codebook (TODO_*)."""
        names: list[str] = []
        for dom in self.raw["domains"].values():
            for st in STAGES:
                names += dom[st]
        for o in self.raw["outcomes"].values():
            names += o["items"]
        names += [c["var"] for c in self.raw["covariates"].values()]
        names += [v for v in self.raw["leader_vars"].values() if isinstance(v, str)]
        return [n for n in names if n.lower().startswith("todo_")]

"""Reproducibility: every run writes config, environment, dataset hashes, logs and results."""
from __future__ import annotations

import json
import logging
import os
import platform
import random
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PACKAGES = ["numpy", "pandas", "scikit-learn", "xgboost-cpu", "lightgbm", "scipy", "pyarrow", "psutil"]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def environment() -> dict:
    vers = {}
    for p in PACKAGES:
        try:
            vers[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            vers[p] = None
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip() or None
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "src", "scripts", "configs"], cwd=ROOT,
                                    capture_output=True, text=True).stdout.strip())
    except FileNotFoundError:
        commit, dirty = None, None
    import hashlib

    import psutil
    h = hashlib.sha256()
    for p in sorted([*ROOT.glob("src/**/*.py"), *ROOT.glob("scripts/*"), *ROOT.glob("configs/*"), ROOT / "uv.lock"]):
        if p.is_file():
            h.update(str(p.relative_to(ROOT)).encode())
            h.update(p.read_bytes())
    return {"code_sha256": h.hexdigest(),"python": sys.version, "platform": platform.platform(), "processor": platform.processor(),
            "cpu_count": os.cpu_count(), "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
            "packages": vers, "git_commit": commit, "git_dirty": dirty}


class Run:
    def __init__(self, name: str, config: dict):
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.dir = ROOT / "results" / name / stamp
        self.dir.mkdir(parents=True, exist_ok=True)
        self.write_json("config.json", config)
        self.write_json("environment.json", environment())
        manifest = ROOT / "data" / "MANIFEST.json"
        if manifest.exists():
            self.write_json("dataset_manifest.json", json.loads(manifest.read_text()))
        self.log = logging.getLogger(name)
        self.log.setLevel(logging.INFO)
        self.log.handlers.clear()
        fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
        for h in (logging.FileHandler(self.dir / "run.log"), logging.StreamHandler(sys.stdout)):
            h.setFormatter(fmt)
            self.log.addHandler(h)
        self.log.info("run dir %s", self.dir)

    def write_json(self, fname: str, obj) -> None:
        (self.dir / fname).write_text(json.dumps(obj, indent=2, default=_default))


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)

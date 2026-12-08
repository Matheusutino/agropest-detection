"""Shared helpers: paths, config, seeding, JSON/CSV IO, environment capture."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
IMAGE_SIZE = 512

# Each dataset is an independent benchmark (own audit, split, trainings, results). The active dataset is chosen by
# the AGROPEST_DATASET environment variable (set by reproduce.py --dataset before any project module is imported) so
# that subprocesses (e.g. the D-FINE runner) see the same dataset.
DATASETS = ["insect12c", "cotton", "wheat"]
DATASET = os.environ.get("AGROPEST_DATASET", "insect12c")
assert DATASET in DATASETS, f"unknown dataset {DATASET!r}; expected one of {DATASETS}"


def load_config() -> dict:
    """Experiment configuration with every ``{dataset}`` placeholder in ``paths`` resolved for the active dataset."""
    with open(ROOT / "configs" / "experiment.yaml") as f:
        cfg = yaml.safe_load(f)
    assert cfg["seed"] == SEED and cfg["image_size"] == IMAGE_SIZE
    cfg["dataset"] = DATASET
    cfg["dataset_info"] = cfg["datasets"][DATASET]
    cfg["paths"] = {k: v.format(dataset=DATASET) for k, v in cfg["paths"].items()}
    return cfg


def rp(*parts: str | Path) -> Path:
    """results/<dataset>/..."""
    return p("results", DATASET, *parts)


def fp(*parts: str | Path) -> Path:
    """results/<dataset>/... (figures live next to the tables of their stage)"""
    return p("results", DATASET, *parts)


def p(*parts: str | Path) -> Path:
    """Path relative to project root."""
    return ROOT.joinpath(*map(str, parts))


def seed_everything(seed: int = SEED, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def write_json(path: Path, obj: Any, overwrite: bool = True) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise FileExistsError(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, default=_json_default, ensure_ascii=False)
    os.replace(tmp, path)


def read_json(path: Path) -> Any:
    with open(path) as f:
        return json.load(f)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def git_rev(path: Path) -> str | None:
    try:
        return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return None


def environment_info() -> dict:
    import importlib.metadata as md

    info = {
        "python": sys.version,
        "platform": platform.platform(),
        "packages": {},
    }
    for pkg in ["torch", "torchvision", "ultralytics", "rfdetr", "pycocotools", "faster-coco-eval",
                "numpy", "pandas", "opencv-python-headless", "pillow", "transformers", "supervision",
                "iterative-stratification", "imagehash", "scipy", "matplotlib"]:
        try:
            info["packages"][pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            info["packages"][pkg] = None
    try:
        import torch

        info["cuda"] = torch.version.cuda
        info["cudnn"] = torch.backends.cudnn.version()
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["gpu_total_memory_mb"] = torch.cuda.get_device_properties(0).total_memory / 2**20
    except ImportError:
        pass
    try:
        info["nvidia_smi"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"], text=True
        ).strip()
    except Exception:
        pass
    try:
        info["cpu"] = subprocess.check_output("lscpu | grep 'Model name'", shell=True, text=True).strip()
    except Exception:
        pass
    info["dfine_repo_revision"] = git_rev(ROOT / "third_party" / "dfine")
    info["dataset"] = DATASET
    if DATASET == "insect12c":
        info["insect12c_repo_revision"] = git_rev(ROOT / "data" / "raw" / "insect12c" / "repo")
    return info


def fmt_pct(x: float | None, nd: int = 1) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    return f"{100 * x:.{nd}f}"

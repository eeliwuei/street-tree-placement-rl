"""Central path and interpreter settings for the repository.

Every script resolves files relative to the repository root (``ROOT``), so the code runs from any
checkout location. Large inputs (site rasters, downloads, run outputs) live under ``DATA_ROOT``,
which defaults to the repository root and can be moved with the ``TREE_RL_DATA`` environment variable.

The study used separate Python environments for SOLWEIG, PyTorch training, global data building,
LiDAR processing, canopy correction and the field-data check. Their interpreters are read from
environment variables and default to the current interpreter, so a single environment that has all
packages installed also works.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get("TREE_RL_DATA", ROOT)).resolve()


def _py(var: str) -> str:
    return os.environ.get(var, sys.executable)


PY_SOLWEIG = _py("TREE_RL_PY_SOLWEIG")   # solweig==0.1.0b103, numpy, scipy, rasterio
PY_TORCH = _py("TREE_RL_PY_TORCH")       # torch (policy training, surrogate, canopy U-Net)
PY_GLOBAL = _py("TREE_RL_PY_GLOBAL")     # rasterio, pyproj, shapely, pyarrow (open-data sites)
PY_LIDAR = _py("TREE_RL_PY_LIDAR")       # laspy[lazrs] (LiDAR sites and canopy truth)
PY_CANOPY = _py("TREE_RL_PY_CANOPY")     # segmentation-models-pytorch, xgboost
PY_SAT = _py("TREE_RL_PY_SAT")           # field-data check (pystac-client, planetary-computer)


def data_path(*parts) -> Path:
    """Path under DATA_ROOT (site rasters, downloads, run outputs)."""
    return DATA_ROOT.joinpath(*parts)


def resolve(p) -> Path:
    """Resolve a path stored in a registry or site.json: relative paths are taken from DATA_ROOT."""
    p = Path(p)
    return p if p.is_absolute() else DATA_ROOT / p


if __name__ == "__main__":
    print(f"ROOT={ROOT}\nDATA_ROOT={DATA_ROOT}")
    for k in ("PY_SOLWEIG", "PY_TORCH", "PY_GLOBAL", "PY_LIDAR", "PY_CANOPY", "PY_SAT"):
        print(f"{k}={globals()[k]}")

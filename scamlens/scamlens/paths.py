"""Where datasets, checkpoints and run artifacts live.

Large files go on the external SSD (specs/architecture.md section 9.4), not the
internal disk or git. The root is SCAMLENS_DATA_ROOT, default
/Volumes/SATECHI/scamlens. If the drive is not mounted, data_root() raises
instead of silently creating the path on the internal disk.
"""

from __future__ import annotations

import os
from pathlib import Path

DEFAULT_DATA_ROOT = Path("/Volumes/SATECHI/scamlens")
SUBDIRS = ("data/raw", "data/processed", "checkpoints", "runs", "reports")


class DataRootUnavailable(RuntimeError):
    pass


def data_root() -> Path:
    root = Path(os.environ.get("SCAMLENS_DATA_ROOT", DEFAULT_DATA_ROOT))
    # /Volumes/<name> only exists while the drive is mounted; refuse to create it.
    if root.is_relative_to("/Volumes") and not Path(*root.parts[:3]).is_dir():
        raise DataRootUnavailable(
            f"{Path(*root.parts[:3])} is not mounted. Connect the drive or set SCAMLENS_DATA_ROOT."
        )
    for sub in SUBDIRS:
        (root / sub).mkdir(parents=True, exist_ok=True)
    return root


def raw_dir() -> Path:
    return data_root() / "data" / "raw"


def processed_dir() -> Path:
    return data_root() / "data" / "processed"


def checkpoints_dir() -> Path:
    return data_root() / "checkpoints"


def runs_dir() -> Path:
    return data_root() / "runs"


def reports_dir() -> Path:
    return data_root() / "reports"

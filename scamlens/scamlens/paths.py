"""Where datasets, checkpoints and run artifacts live.

Large files go on an external drive (specs/architecture.md section 9.4), not
the internal disk or git. The root is the SCAMLENS_DATA_ROOT environment
variable, for example /Volumes/<drive>/scamlens. data_root() raises when it is
unset, or when it names a /Volumes drive that is not mounted, instead of
silently creating the path on the internal disk.
"""

from __future__ import annotations

import os
from pathlib import Path

ENV_VAR = "SCAMLENS_DATA_ROOT"
SUBDIRS = ("data/raw", "data/processed", "checkpoints", "runs", "reports")


class DataRootUnavailable(RuntimeError):
    pass


def configured_root() -> Path:
    """The configured root as a path, without checking or creating anything.

    Used for default arguments. Unset, it is a relative placeholder that
    data_root() refuses, so nothing is ever written there.
    """
    return Path(os.environ.get(ENV_VAR, "SCAMLENS_DATA_ROOT-unset"))


def data_root() -> Path:
    if ENV_VAR not in os.environ:
        raise DataRootUnavailable(f"Set {ENV_VAR} to the data root, for example /Volumes/<drive>/scamlens.")
    root = configured_root()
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

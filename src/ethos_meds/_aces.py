"""The isolated ACES labeling environment: built with uv from a committed lockfile on first use.

ACES and the MEDS-EIC-AR labeler need ``meds>=0.4`` and ``polars>=1.30``; ETHOS-ARES pins ``meds==0.3.3``
(through ``meds_transforms==0.1.1``) and ``pyarrow==20.0.0``. The two cannot share an environment, so task
labeling runs ``_aces_env/_aces_worker.py`` in a separate one. The environment lives in
``$ETHOS_MEDS_ACES_ENV`` or ``~/.cache/ethos_meds/aces-env-<lock digest>``; prebuild it on offline cluster
nodes with ``python -m ethos_meds._aces``. Its lock digest is recorded with every prediction artifact.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from importlib.resources import files
from pathlib import Path

RESOURCES = files("ethos_meds") / "_aces_env"


def lock_digest() -> str:
    data = b"".join((RESOURCES / name).read_bytes() for name in ("pyproject.toml", "uv.lock"))
    return f"sha256:{hashlib.sha256(data).hexdigest()}"


def environment() -> Path:
    """The environment's python, building it on first use."""
    root = Path(os.environ.get("ETHOS_MEDS_ACES_ENV") or Path.home() / ".cache" / "ethos_meds"
                / f"aces-env-{lock_digest().split(':')[1][:16]}")
    python = root / ".venv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    if python.is_file() and (root / ".complete").is_file():
        return python
    from uv import find_uv_bin

    root.mkdir(parents=True, exist_ok=True)
    for name in ("pyproject.toml", "uv.lock"):
        shutil.copyfile(RESOURCES / name, root / name)
    env = {**os.environ, "UV_PROJECT_ENVIRONMENT": str(root / ".venv")}
    subprocess.run([find_uv_bin(), "sync", "--frozen", "--no-install-project", "--project", str(root)],
                   check=True, env=env)
    (root / ".complete").write_text(lock_digest())
    return python


def label(work: Path) -> dict:
    """Run the worker on a prepared work directory; return its report (raises when the task is rejected)."""
    worker = Path(str(RESOURCES / "_aces_worker.py"))
    result = subprocess.run([str(environment()), "-I", str(worker), str(work)], capture_output=True, text=True)
    report = json.loads((work / "report.json").read_text()) if (work / "report.json").is_file() else {}
    if result.returncode != 0:
        detail = report.get("error") or result.stderr[-4000:]
        raise ValueError(f"ACES labeling failed: {detail}")
    return report


if __name__ == "__main__":
    print(environment(), file=sys.stdout)

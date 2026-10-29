"""Local data and reference locations, kept in one place.

``configs/paths.json`` (local, not in git) overrides ``configs/paths.example.json``; an environment variable
``CARDIOMRI_<KEY>`` (e.g. ``CARDIOMRI_DATA_ROOT``) overrides both.  Manifests, configs and the version registry store
paths as ``${key}/...``; :func:`resolve` / :func:`expand` turn them into local paths (``~`` is expanded).

Keys:
* ``data_root``      -- datasets (EMIDEC, MyoPS 2020, Karim, Sunnybrook, v4_derived conversions);
* ``hf_cmr_multi``   -- Hugging Face cache of CMR-MULTI (``datasets--TaipingQu--CMR-MULTI``);
* ``nnunet_work``    -- nnU-Net work folder (raw / preprocessed / results; Karim external set);
* ``v032_root``      -- the frozen CardioMRI v0.3.2 project (reference weights and outputs);
* ``v031_reference`` -- the archived v0.3.1 CPU reference (operator parity test only).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from string import Template

ROOT = Path(__file__).resolve().parents[1]
KEYS = ("data_root", "hf_cmr_multi", "nnunet_work", "v032_root", "v031_reference")
_CACHE: dict[str, str] | None = None


def _values() -> dict[str, str]:
    global _CACHE
    if _CACHE is None:
        values: dict[str, str] = {}
        for name in ("paths.example.json", "paths.json"):
            path = ROOT / "configs" / name
            if path.exists():
                values.update(json.loads(path.read_text(encoding="utf-8")))
        for key in KEYS:
            env = os.environ.get(f"CARDIOMRI_{key.upper()}")
            if env:
                values[key] = env
        _CACHE = {k: str(Path(os.path.expanduser(v))) for k, v in values.items()}
    return _CACHE


def get(key: str) -> Path:
    """Local location of ``key`` (see the module docstring)."""
    return Path(_values()[key])


def resolve(text: str) -> str:
    """``${key}/rest`` -> local path string; text without a placeholder is returned unchanged."""
    if "${" not in text:
        return text
    out = Template(text).substitute(_values())
    return str(Path(out.replace("\\", "/")))


def expand(path: str | Path) -> Path:
    return Path(resolve(str(path)))

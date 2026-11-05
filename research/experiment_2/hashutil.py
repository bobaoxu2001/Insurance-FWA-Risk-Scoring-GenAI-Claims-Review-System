"""Shared hashing and git/environment capture. No models."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = Path(__file__).resolve().parent


def sha256_file(path: Path) -> dict:
    if not path.exists():
        return {"path": str(_rel(path)), "exists": False}
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return {
        "path": str(_rel(path)),
        "exists": True,
        "sha256": h.hexdigest(),
        "bytes": path.stat().st_size,
    }


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_json(obj) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return sha256_text(payload)


def hash_id_list(ids) -> str:
    return sha256_text("\n".join(map(str, ids)))


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def git_capture() -> dict:
    def _run(args):
        try:
            return subprocess.check_output(args, cwd=REPO_ROOT, text=True).strip()
        except Exception as exc:  # noqa: BLE001
            return f"<unavailable: {exc}>"

    return {
        "branch": _run(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
        "head": _run(["git", "rev-parse", "HEAD"]),
        "status": _run(["git", "status", "--short"]),
        "log_1": _run(["git", "log", "-1", "--oneline"]),
    }


def env_capture() -> dict:
    info = {
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
    }
    for name in ("numpy", "pandas", "sklearn"):
        try:
            mod = __import__(name)
            info[f"{name}_version"] = getattr(mod, "__version__", "unknown")
        except Exception as exc:  # noqa: BLE001
            info[f"{name}_version"] = f"<unavailable: {exc}>"
    return info

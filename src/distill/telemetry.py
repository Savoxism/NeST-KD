"""Run provenance: `run.json` pins the config, git commit, graph and environment.

Every file a run writes carries its `run_id`, since the logs are opened in append
mode and a reused `save_dir` would otherwise interleave runs.
"""

import json
import os
import platform
import subprocess
import time
import uuid
from typing import Any


def new_run_id() -> str:
    """Sortable and unique: a timestamp for reading, 6 hex for collisions."""
    return f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"


def _git_state() -> dict[str, Any]:
    def run(*args: str) -> str | None:
        try:
            return subprocess.check_output(
                args, stderr=subprocess.DEVNULL, text=True, timeout=10
            ).strip()
        except Exception:
            return None

    sha = run("git", "rev-parse", "HEAD")
    status = run("git", "status", "--porcelain")
    return {
        "sha": sha,
        # A dirty tree means the code that ran is not the code the sha names, and
        # a result from it cannot be reproduced from the commit alone.
        "dirty": None if status is None else bool(status.strip()),
        "branch": run("git", "rev-parse", "--abbrev-ref", "HEAD"),
    }


def _config_snapshot(config: Any) -> dict[str, Any]:
    """Every public attribute, JSON-safe. Defaults included on purpose.

    Recording only the overrides would leave a run's meaning dependent on what the
    config class happened to contain that week.
    """
    snapshot: dict[str, Any] = {}
    for name in dir(config):
        if name.startswith("_"):
            continue
        value = getattr(config, name, None)
        if callable(value):
            continue
        if isinstance(value, (str, int, float, bool, type(None))):
            snapshot[name] = value
        elif isinstance(value, (list, tuple)):
            snapshot[name] = [
                v if isinstance(v, (str, int, float, bool, type(None))) else str(v)
                for v in value
            ]
        else:
            snapshot[name] = str(value)
    return snapshot


def _environment() -> dict[str, Any]:
    env: dict[str, Any] = {"python": platform.python_version()}
    try:
        import torch

        env["torch"] = torch.__version__
        env["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            env["gpu"] = torch.cuda.get_device_name(0)
            env["gpu_memory_gb"] = round(
                torch.cuda.get_device_properties(0).total_memory / 2**30, 1
            )
    except Exception:
        pass
    try:
        import transformers

        env["transformers"] = transformers.__version__
    except Exception:
        pass
    return env


def write_run_manifest(
    save_dir: str,
    run_id: str,
    config: Any,
    artifact: dict | None = None,
    extra: dict | None = None,
) -> str | None:
    """Write `run.json` once, at the start of training."""
    if not save_dir:
        return None
    os.makedirs(save_dir, exist_ok=True)

    manifest: dict[str, Any] = {
        "run_id": run_id,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "git": _git_state(),
        "env": _environment(),
        "config": _config_snapshot(config),
    }
    if artifact is not None:
        # The graph is half the method: two runs with identical configs but
        # different graphs are different experiments, and only the fingerprint
        # and the build stats say which graph was used.
        manifest["artifact"] = {
            "metadata": artifact.get("metadata", {}),
            "graph_stats": {
                key: value
                for key, value in artifact.get("graph_stats", {}).items()
                if isinstance(value, (int, float, str, bool))
            },
        }
    if extra:
        manifest.update(extra)

    path = os.path.join(save_dir, "run.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=1, sort_keys=True, default=str)
    print(f"Run manifest: {path} (run_id={run_id})")
    return path

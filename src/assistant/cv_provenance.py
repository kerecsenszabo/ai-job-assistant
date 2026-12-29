"""Identify the exact source CV used for a generated report."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any


def canonical_json_sha256(value: object) -> str:
    """Hash parsed JSON exactly as Lifemem does for document version identity."""
    canonical = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(canonical).hexdigest()


def _git_ref(path: Path) -> str | None:
    """Return repo@commit:path for a clean tracked file, or None outside git."""
    resolved = path.resolve()
    try:
        root_result = subprocess.run(
            ["git", "-C", str(resolved.parent), "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if root_result.returncode != 0:
            return None
        root = Path(root_result.stdout.strip())
        relative = resolved.relative_to(root).as_posix()
        tracked = subprocess.run(
            ["git", "-C", str(root), "ls-files", "--error-unmatch", "--", relative],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if tracked.returncode != 0:
            return None
        commit_result = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--short=12", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if commit_result.returncode != 0:
            return None
        status = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain", "--", relative],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        revision = "worktree" if status.stdout.strip() else commit_result.stdout.strip()
        return f"{root.name}@{revision}:{relative}"
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def source_cv_provenance(path: Path, *, extracted: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return report fields identifying a JSON source CV or a PDF-extracted CV."""
    result: dict[str, Any] = {}
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        result["source_cv_sha256"] = canonical_json_sha256(data)
        if isinstance(data, dict):
            version = data.get("schema_version")
            if isinstance(version, int) and not isinstance(version, bool):
                result["source_cv_schema_version"] = version
    elif extracted is not None:
        result["source_cv_sha256"] = canonical_json_sha256(extracted)
    ref = _git_ref(path)
    if ref is not None:
        result["source_cv_ref"] = ref
    return result

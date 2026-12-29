"""Optional thin client for the Lifemem knowledge base (local CLI, no network)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path


class LifememUnavailable(RuntimeError):
    """Raised when the optional Lifemem executable is not installed."""


def executable() -> str | None:
    configured = os.environ.get("LIFEMEM_BIN")
    if configured:
        return configured
    return shutil.which("lifemem")


def _run(arguments: list[str], *, timeout: int = 30) -> dict:
    binary = executable()
    if not binary:
        raise LifememUnavailable(
            "Lifemem is not installed. Install it and run `lifemem career sync` first, "
            "or set LIFEMEM_BIN to the executable."
        )
    try:
        completed = subprocess.run(
            [binary, *arguments],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except OSError as exc:
        raise LifememUnavailable(f"Cannot run Lifemem at {binary}: {exc}") from exc
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip()
        raise LifememUnavailable(f"Lifemem command failed: {detail or 'unknown error'}")
    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise LifememUnavailable("Lifemem returned invalid JSON.") from exc
    if not isinstance(payload, dict):
        raise LifememUnavailable("Lifemem returned an unexpected response.")
    return payload


def search(question: str, top_k: int = 5) -> list[str]:
    """Return page-cited snippets from Lifemem, obeying its exposure policy."""
    payload = _run(
        ["kb", "search", question, "--limit", str(max(1, min(top_k, 20))), "--json"]
    )
    hits = payload.get("hits", [])
    if not isinstance(hits, list):
        return []
    chunks: list[str] = []
    for hit in hits:
        if not isinstance(hit, dict):
            continue
        citation = (
            f"{hit.get('document_id')} v{hit.get('version')} p{hit.get('page')}"
            f" · {hit.get('title', '')}"
        )
        chunks.append(f"[{citation}]\n{hit.get('text', '')}")
    return chunks


def register_artifact(report_path: Path, job_slug: str, title: str) -> dict | None:
    """Best-effort registration of a generated CV report with Lifemem."""
    if os.environ.get("JOB_ASSISTANT_LIFEMEM", "1").lower() in {"0", "false", "no"}:
        return None
    if executable() is None:
        return None
    payload = _run(
        [
            "career",
            "register-artifact",
            "--job",
            job_slug,
            "--file",
            str(report_path),
            "--title",
            title,
            "--json",
        ],
        timeout=60,
    )
    return payload

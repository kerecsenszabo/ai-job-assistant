from __future__ import annotations

import json
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest

from assistant import lifemem_kb


def test_search_builds_citations_and_uses_json_cli(monkeypatch):
    completed = subprocess.CompletedProcess(
        args=[],
        returncode=0,
        stdout=json.dumps(
            {
                "hits": [
                    {
                        "document_id": "d_1",
                        "version": 2,
                        "page": 3,
                        "title": "Synthetic CV",
                        "text": "Python evidence",
                    }
                ]
            }
        ),
        stderr="",
    )
    run = Mock(return_value=completed)
    monkeypatch.setattr(lifemem_kb, "executable", lambda: "/bin/lifemem")
    monkeypatch.setattr(subprocess, "run", run)
    chunks = lifemem_kb.search("Python", top_k=5)
    assert chunks == ["[d_1 v2 p3 · Synthetic CV]\nPython evidence"]
    run.assert_called_once_with(
        ["/bin/lifemem", "kb", "search", "Python", "--limit", "5", "--json"],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


def test_missing_lifemem_has_actionable_error(monkeypatch):
    monkeypatch.setattr(lifemem_kb, "executable", lambda: None)
    with pytest.raises(lifemem_kb.LifememUnavailable, match="Lifemem is not installed"):
        lifemem_kb.search("Python")


def test_register_artifact_is_optional_and_can_be_disabled(monkeypatch, tmp_path):
    report = tmp_path / "x.report.json"
    report.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(lifemem_kb, "executable", lambda: None)
    assert lifemem_kb.register_artifact(report, "example", "Example") is None

    monkeypatch.setattr(lifemem_kb, "executable", lambda: "/bin/lifemem")
    monkeypatch.setenv("JOB_ASSISTANT_LIFEMEM", "0")
    assert lifemem_kb.register_artifact(report, "example", "Example") is None

"""Repository metadata and CI guardrails."""

from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_ci_test_matrix_matches_supported_python_versions():
    """pyproject classifiers, requires-python, .python-version and the CI matrix stay in sync."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    supported = sorted(
        classifier.rsplit("::", 1)[-1].strip()
        for classifier in project["classifiers"]
        if classifier.startswith("Programming Language :: Python :: 3.")
    )
    assert supported == ["3.12", "3.13", "3.14"]
    assert project["requires-python"] == f">={supported[0]}"
    assert (ROOT / ".python-version").read_text(encoding="utf-8").strip() == supported[-1]

    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    matrix_line = next(line for line in ci.splitlines() if "python:" in line and "[" in line)
    for version in supported:
        assert f'"{version}"' in matrix_line, version
    assert "ubuntu-latest" in ci
    assert "macos" not in ci.lower()
    assert "for py in 3.12 3.14" in ci  # wheel smoke test on oldest and newest supported Python


def test_ruff_targets_oldest_supported_python():
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert config["tool"]["ruff"]["target-version"] == "py312"

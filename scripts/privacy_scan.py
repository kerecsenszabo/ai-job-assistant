#!/usr/bin/env python3
"""Privacy scanner: fail if tracked files contain personal data or secrets.

Scans git-tracked files (or paths you pass, or --staged for the index) for:
email addresses outside example/noreply domains, international phone numbers,
absolute home-directory paths, and credential patterns.

Run: uv run python scripts/privacy_scan.py
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
EMAIL_ALLOWED_DOMAINS = (
    "example.com",
    "example.org",
    "example.net",
    "users.noreply.github.com",
    "noreply.github.com",
)
PHONE_RE = re.compile(r"(?<![\w+.-])\+\d{1,3}[ -]\(?\d{1,4}\)?[ -]?\d{3,4}[ -]?\d{3,4}(?![\w-])")
HOME_PATH_RE = re.compile(r"(?:/Users/|/home/|[A-Za-z]:\\Users\\)[A-Za-z0-9._-]+")
SECRET_PATTERNS = (
    ("private key", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")),
    (
        "GitHub token",
        re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b"),
    ),
    ("API key", re.compile(r"\bsk-(?:ant-|proj-)?[A-Za-z0-9_-]{20,}\b")),
    ("AWS access key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("Slack token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b")),
    ("Google API key", re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b")),
    (
        "JWT",
        re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{8,}\b"),
    ),
    (
        "credential",
        re.compile(
            r"(?i)\b(?:password|passwd|pwd|api[_-]?key|access[_-]?token|secret[_-]?key"
            r"|client[_-]?secret)\s*[:=]\s*['\"]?[A-Za-z0-9_\-./+]{8,}"
        ),
    ),
)
BINARY_SUFFIXES = {
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".ico",
    ".webp",
    ".woff",
    ".woff2",
    ".pdf",
    ".whl",
    ".gz",
    ".zip",
    ".db",
    ".sqlite",
    ".sqlite3",
}
MAX_FILE_BYTES = 2_000_000


@dataclass(frozen=True)
class Finding:
    path: str
    line: int
    kind: str
    match: str

    def __str__(self) -> str:
        return f"{self.path}:{self.line}: {self.kind}: {self.match}"


def mask(value: str) -> str:
    if len(value) <= 6:
        return value[0] + "***"
    return f"{value[:3]}***{value[-2:]}"


def _email_allowed(email: str) -> bool:
    domain = email.rsplit("@", 1)[-1].lower()
    return domain in EMAIL_ALLOWED_DOMAINS or domain.endswith(".example")


def scan_text(relpath: str, text: str) -> list[Finding]:
    findings: list[Finding] = []
    for number, line in enumerate(text.splitlines(), start=1):
        for match in EMAIL_RE.finditer(line):
            if not _email_allowed(match.group(0)):
                findings.append(Finding(relpath, number, "email address", mask(match.group(0))))
        for match in PHONE_RE.finditer(line):
            findings.append(Finding(relpath, number, "phone number", mask(match.group(0))))
        for match in HOME_PATH_RE.finditer(line):
            findings.append(Finding(relpath, number, "absolute home path", mask(match.group(0))))
        for kind, pattern in SECRET_PATTERNS:
            if kind == "credential" and ("environ" in line or "getenv" in line):
                continue
            match = pattern.search(line)
            if match:
                findings.append(Finding(relpath, number, kind, mask(match.group(0))))
    return findings


def _git_files(staged: bool) -> list[str]:
    args = ["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR"]
    if not staged:
        args = ["git", "ls-files"]
    result = subprocess.run(args, cwd=ROOT, check=True, capture_output=True, text=True)
    return [line for line in result.stdout.splitlines() if line.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*")
    parser.add_argument("--staged", action="store_true")
    args = parser.parse_args(argv)
    paths = args.paths or _git_files(args.staged)
    findings: list[Finding] = []
    scanned = 0
    for relpath in paths:
        path = ROOT / relpath
        if not path.is_file() or path.suffix.lower() in BINARY_SUFFIXES:
            continue
        if path.stat().st_size > MAX_FILE_BYTES:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        scanned += 1
        findings.extend(scan_text(relpath, text))
    if findings:
        for finding in findings:
            print(finding, file=sys.stderr)
        print(
            f"Privacy scan failed: {len(findings)} finding(s) in {scanned} file(s).",
            file=sys.stderr,
        )
        return 1
    print(f"Privacy scan passed: {scanned} file(s) scanned, no personal data or secrets found.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

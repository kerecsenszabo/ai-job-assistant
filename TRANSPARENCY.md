# Transparency: how AI Job Assistant was built

AI Job Assistant is an AI-assisted project. This page records who did what, with which
tools, what was verified, and what was not.

## At a glance

| | |
|---|---|
| **Releases** | v0.3.2 (legacy Chroma removal), v0.3.1 (PyPI publishing), v0.2.0 (Lifemem integration and project baseline), all 2026-12-29 |
| **Maintainer / human** | Kerecsen Szabó ([@kerecsenszabo](https://github.com/kerecsenszabo)) — product direction, decisions, accountability |
| **AI coding agent** | OpenCode — Plan agent for design discussion, Build agent for implementation |
| **Model** | DeepSeek V4.1 Flash 1214 (`deepseek-v4.1-flash:1214`), provider: Ollama Cloud |
| **Where** | macOS (arm64), Python 3.14, uv, pytest, Ruff |
| **Commit authorship** | Commits use the maintainer's git identity; the agent wrote the code and commit messages |

## Who did what

**Decisions made by the human**

- The goal: local, evidence-first CV tailoring with audited rewrites, model benchmarking
  and a way to chat with the documents used.
- Keep the assistant optional for Lifemem: Lifemem must never depend on this repository.
- Use Lifemem as the document knowledge base and history instead of maintaining a second
  Chroma/embedding index.
- Unify licensing (Apache-2.0), governance, CI, release tagging and transparency with
  Lifemem and kerecsen.xyz.

**Work done by the AI agent (under the maintainer's direction)**

- Implemented the Lifemem CLI client, retired the chat indexing path, and added the
  best-effort report-registration hook.
- Added tests for the client, updated chat tests, and kept generation working when
  Lifemem is absent.
- Added licence, NOTICE, security policy, contributing guide, changelog, transparency
  page, CI/release workflows and repository privacy scanner.
- Ran tests, lint, formatting, privacy scan, wheel build and smoke checks.

## Toolchain at v0.2.0

| Purpose | Tool |
|---|---|
| Language | Python ≥ 3.12 (built and tested on 3.12, 3.13, 3.14) |
| Package / env manager | uv, Hatchling build backend |
| LLM runtime | Ollama / Ollama Cloud via `langchain-ollama` |
| PDF and extraction | `pdfplumber`, Tectonic or pdflatex |
| Persistence | Lifemem local CLI for chat/report history; local caches/SQLite for runs |
| Tests | pytest |
| Lint / format | Ruff |
| CI | GitHub Actions on `ubuntu-latest`: lint + privacy scan; tests on Python 3.12, 3.13 and 3.14; wheel build + smoke on 3.12 and 3.14 |
| Release | Push tag `v*` → wheel build/smoke and GitHub release |

No telemetry is sent by this project. Generation and chat call the model provider chosen
by the user; Lifemem itself remains local and offline.

## What was verified — and what was not

**Verified for v0.3.2**

- Legacy Chroma/embedding modules, tests and heavy dependencies are removed.
- Full pytest suite passes locally on Python 3.12, 3.13 and 3.14 (after removing the retired Chroma tests).
- Ruff check and format checks pass.
- Repository privacy scan passes over tracked files.
- Wheel builds and the installed CLI starts.

**Not verified**

- A real end-to-end chat answer through Ollama on every provider/model combination.
- Generated CV accuracy and factual correctness; automated review is not a guarantee.
- Windows was not exercised.
- No independent security audit or human line-by-line review. The code is AI-generated and
  may contain subtle bugs despite tests.

## Personal data

Real CVs, job descriptions, generated reports and model responses stay outside version
control (`data/cv.json`, `data/job_descriptions/`, `output/`, `.env` are gitignored).
Fixtures and examples use synthetic people and example domains. The chat path reads
Lifemem, which enforces `LIFEMEM_EXPOSE_SENSITIVITY`; CVs and generated reports are
private there by default. Report registration is best-effort and never blocks generation.

## Sources consulted

The design was informed by the maintainer's local projects (Lifemem, kerecsen.xyz) and
public documentation for Ollama, LangChain, Chroma, MCP and Python packaging. No code was
copied from third-party projects; dependencies retain their own licences.

## Reproduce the checks

```bash
git clone https://github.com/kerecsenszabo/ai-job-assistant && cd ai-job-assistant
git checkout v0.2.0
uv sync                      # Python 3.14 from .python-version; project supports >=3.12
uv run pytest
uv run ruff check . && uv run ruff format --check .
uv run python scripts/privacy_scan.py
uv build
```

# Contributing to AI Job Assistant

Thanks for helping! Contributions that keep the tool local, evidence-first and small are
welcome.

## Ground rules

- **Never commit real personal data.** Use synthetic CVs, job descriptions and reports in
  tests, examples, docs and issues. Real CVs, JDs, outputs, caches and `.env` files are
  gitignored — keep it that way.
- **Run the privacy scanner before committing.** `uv run python scripts/privacy_scan.py`
  (or `--staged`) fails on emails outside the example/noreply allowlist, phone numbers,
  absolute home paths and credential shapes. CI runs it on every push and pull request.
- **Lifemem stays optional.** Lifemem must never depend on this repository, and
  `generate` must still work when Lifemem is absent or the KB is empty.
- **Chat is read-only toward the KB.** It uses `lifemem kb search --json` and must not
  bypass the exposure policy or open the Lifemem database directly.
- **Evidence first.** Preserve source facts, audit rewrites and avoid presenting job
  requirements as candidate facts. Generated output still needs human review.
- **No secrets in prompts or outputs.** Never put API keys, tokens or credentials into
  source, fixtures, docs or issue reports.

## Development setup

```bash
git clone https://github.com/kerecsenszabo/ai-job-assistant && cd ai-job-assistant
uv sync                      # dev on Python 3.14 (from .python-version); project supports >=3.12
uv run pytest
uv run ruff check . && uv run ruff format --check .
uv run python scripts/privacy_scan.py
uv build
```

Ollama and Tectonic/pdflatex are only needed for live generation and PDF export; tests use
stubs and synthetic fixtures.

## What to work on

- Bugs and small improvements: open an issue or PR directly.
- Bigger changes (new providers, prompt changes, document formats): open an issue first so
  the evidence and privacy rules stay intact.
- When changing a prompt or output format, add or update tests with synthetic data and
  check that the Lifemem chat/report hooks remain optional.

## Code style

- Python 3.12+ typing, `from __future__ import annotations`, line length 100.
- Supported versions are 3.12, 3.13 and 3.14; CI tests all three on Ubuntu. Do not use syntax
  or stdlib features newer than 3.12 in `src/` or `tests/`.
- `ruff check` and `ruff format --check` must pass.

## Commit and PR conventions

- Keep PRs focused; one concern per PR.
- Describe what changed, how it was tested, and whether AI assistance was used (see
  [TRANSPARENCY.md](TRANSPARENCY.md)).
- Do not include generated personal outputs in commits or screenshots.

## Licence

By contributing, you agree that your contributions are licensed under the Apache License,
Version 2.0 (see [LICENSE](LICENSE) and [NOTICE](NOTICE)).

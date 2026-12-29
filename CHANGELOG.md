# Changelog

All notable changes to AI Job Assistant are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- Versioned portable CV support (`schema_version: 1`, optional professional
  `title`) and source provenance in reports (`source_cv_sha256`,
  `source_cv_schema_version` and a repository/commit `source_cv_ref` when
  available). Lifemem can link reports to the exact CV version by content hash.

### Changed
- Website-only `website` content in legacy CV JSON is ignored instead of being
  appended to the newest experience, so website copy can never become CV evidence.
- Support Python 3.12, 3.13 and 3.14 (`requires-python = ">=3.12"`), with a CI
  test matrix covering all three and wheel smoke tests on 3.12 and 3.14.

## [0.3.2] - 2026-12-29

### Removed
- Legacy Chroma/embedding modules (`vector_store`, `ingest_data`, `embeddings`),
  their tests, and the `chromadb` / `sentence-transformers` dependencies. Chat has
  used Lifemem since 0.2.0.

## [0.3.1] - 2026-12-29

### Added
- PyPI trusted publishing in the release workflow.

### Changed
- Default cloud model updated to `deepseek-v4.1-flash:1214`.

## [0.2.0] - 2026-12-29

### Added
- Optional Lifemem knowledge-base client (`assistant.lifemem_kb`) using the local
  `lifemem kb search --json` and `lifemem career register-artifact --json` interfaces.
- CI (Ruff, privacy scan, pytest), release workflow, governance and transparency docs.
- Apache-2.0 licence, NOTICE, security policy and contributing guide.

### Changed
- `job-assistant chat` is a thin client over Lifemem documents. The Chroma/embedding
  indexing path is no longer used by chat, and `--cv` / `--jobs` are retired.
- `job-assistant generate` attempts to register its report and log a private
  `cv_generated` event in Lifemem when available. Generation still succeeds without
  Lifemem, and `JOB_ASSISTANT_LIFEMEM=0` disables the hook.
- Added `job-assistant --version` and package `assistant.__version__`.
- Relicensed from Unlicense to Apache-2.0.

## [0.1.0] - prior

Initial local evidence-first CV generation, tailoring, benchmarking and document chat.

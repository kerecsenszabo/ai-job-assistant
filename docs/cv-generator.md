# CV Generator Guide

This guide covers CV generation and tailoring. See the [README](../README.md)
for installation, quick-start commands, chat, and cloud setup.

## Inputs

`job-assistant generate` accepts a text-based PDF or structured JSON CV through
`--cv`. When omitted, it uses `JOB_ASSISTANT_CV_PATH`. A job description is
optional and may be a UTF-8 TXT file or text-based PDF passed through `--job`.
The output path must end in `.pdf` and cannot overwrite an input.

PDF import extracts text into the JSON CV schema, checks recognized sections,
and restricts contact fields to values found in the source. These checks can
still miss content or associate facts with the wrong role. Review the saved
`*.source.json` before relying on it. Scanned PDFs require OCR first.

The imported source JSON is an editable intermediate. Reuse it for later
exports and model comparisons to avoid repeating PDF extraction. The
[example CV](../data/cv.example.json) shows the schema. Summaries may be a
string or a list of sentences; languages require an explicit proficiency.
Unknown fields are rejected.

The canonical public source used by this project is
`kerecsen.xyz/data/cv.json`, validated by `kerecsen.xyz/data/cv.schema.json`.
It contains only portable career facts: `schema_version` (currently `1`),
`title`, a string summary and experience `bullets`. Website-only content in
`kerecsen.xyz/data/site.json` is ignored. Legacy website-shaped JSON is still
accepted, but its `website` block is never copied into experience evidence.

## How Tailoring Works

A job description or profile changes emphasis, never candidate facts.

1. The job description is parsed into required, preferred, responsibility, and
   eligibility criteria. Invalid extraction is retried and unsupported criteria
   are discarded.
2. Criteria are matched against the complete original CV using local rules and
   model verification. Production claims require explicit evidence in work
   experience.
3. Relevant skills and bullets are selected while preserving chronology and
   context for unmatched roles. Job-specific CVs use up to 14 skills and a
   recency-aware bullet budget of 8/8/7/6 for the newest through oldest roles.
   Direct requirement matches are selected first; remaining role depth is
   filled with the strongest profile-relevant experience. Every role keeps at
   least four bullets when available.
4. The Profile section always uses the source CV summary unchanged. Job targeting
   changes the selected skills and experience bullets; selected bullets may be
   rewritten with source citations. Unsupported numbers, terms, ownership, scale,
   or prototype-to-production upgrades are rejected. Unsafe wording falls back to
   the original and is recorded in the report.

Without `--job`, the generator ranks the CV's own evidence against the selected
profile. It preserves at least one bullet per role, rewrites supported bullets,
and trims optional material to fit two A4 pages. It keeps the profile summary
fixed to the source CV. Both modes preserve contact details, employers, roles,
dates, education, languages, publications, and certifications from the source.

Targeted runs warn when required or eligibility requirements have no supported
CV evidence. These critical gaps are also listed in `critical_gap_ids` in the
report.

Skills are evidence-backed. The generator recognizes relevant tools and
practices in the source, promotes supported job requirements when present, and
adds canonical skill labels only when the CV supports them. Missing evidence is
not proof that you lack a skill.

## Profiles and Layout

Profiles are available only without `--job`, since an actual posting remains the
primary signal.

| Profile | Focus |
|---|---|
| `generic-ml` | Broad machine-learning engineering; the default |
| `ai-engineering-agentic` | Agents, RAG, GenAI, and production LLM systems |
| `ml-engineering-pipelines` | Classical ML, data, validation, and training pipelines |

Generated PDFs use a clean, ATS-friendly layout. The input PDF's design is not
preserved. Targeted CVs default to 12 pt A4 with 1.6 cm margins; generic CVs
default to 11 pt and may reduce to 10 pt with tighter margins to fit two pages.
Explicit `--font-size` or `--margin-cm` values disable automatic layout
fallbacks. Targeted page count depends on content.

## Outputs

Beside the requested PDF, generation writes:

- `*.json`: the structured CV used for this run.
- `*.tex`: the rendered LaTeX source.
- `*.report.json`: requirements, matches, evidence, rewrite verdicts, warnings,
  layout details, timings, and source CV provenance. `source_cv_sha256` is the
  canonical JSON hash used by Lifemem for document versions; it works for both
  JSON and PDF-extracted CVs. `source_cv_schema_version` is set for JSON input,
  and `source_cv_ref` adds a repository reference such as
  `kerecsen.xyz@<commit>:data/cv.json` for a clean tracked JSON file (or
  `@worktree` when it has uncommitted edits).
- `*.source.json`: extracted facts when the input was a PDF.

The source JSON is saved before tailoring and compilation, so it can remain
available if a later step fails. Generated files contain personal data and
belong in `output/`.

The report's CV-evidenced job match measures how much source evidence supports
the job requirements. It is not a hiring probability and never appears in the
application CV. Required and eligibility items are weighted more heavily than
preferred items and responsibilities; rewriting does not change the score.

## Options and Caches

Run `uv run job-assistant generate --help` for every option. Common choices:

| Option | Purpose |
|---|---|
| `--cv FILE` | Source PDF or JSON; defaults to `JOB_ASSISTANT_CV_PATH` |
| `--job FILE` | Target job description; omit for profile-based generation |
| `--profile ID` | Profile for runs without `--job`; default `generic-ml` |
| `--provider {local,cloud}` | Use Ollama locally or in the cloud; default cloud |
| `--model NAME` | Ollama model; provider-specific defaults are shown below |
| `--cloud` | Shortcut for `--provider cloud` |
| `--paper-size {a4,letter}` | PDF page size; default A4 |
| `--font-size {10,11,12}` | Base font size |
| `--margin-cm CM` | Page margins from 0.5 to 5 cm |
| `--rubric FILE` | Override scoring weights for a job-specific run |
| `--retries N` | Additional corrective attempts per stage; default 0 |

Parsed job analyses and completed matches are cached under `output/`. Use
`--refresh-job-analysis`, `--refresh-matching`, or `--no-matching-cache` when a
cache is stale or incompatible. Rubric and refresh options require a job
description. Cached files contain personal data.

## Model Configuration

Run `job-assistant models` for an accessible overview of the active provider,
the default model for each provider, and available model suggestions. Use
`job-assistant models --json` for scripting.

The cloud default is `deepseek-v4.1-flash:1214` and is selected automatically.
The local default is `granite4.2:3b`; `qwen3.5:2b` is the low-memory suggestion.
`gemma4:31b-cloud` had the highest recorded match coverage. Cloud runs require
`OLLAMA_API_KEY`. Select local processing explicitly with `--provider local` or
`JOB_ASSISTANT_PROVIDER=local`.

Provider defaults can be changed in `.env`:

```bash
JOB_ASSISTANT_PROVIDER=cloud
JOB_ASSISTANT_MODEL=granite4.2:3b
JOB_ASSISTANT_CLOUD_MODEL=deepseek-v4.1-flash:1214
```

`--model` overrides the selected provider's default for one run.
Any other installed Ollama model can be selected by name with `--model`.

## Benchmarks

Use `job-assistant benchmark models` to list the suite, `benchmark run` to
compare models, and `benchmark report` to inspect results. The runner measures
tailoring rather than PDF compilation and stores complete CVs, evidence, and
rewrite audits in `output/benchmarks.sqlite`.

`benchmark run` uses `JOB_ASSISTANT_CV_PATH` unless `--cv` is provided. Use
multiple `--jobs` paths, `--repeat`, `--pull`, and `--database` as needed. Pass
the same database to `run` and `report`; reports use the latest run unless
`--run-id` is supplied. Benchmark model responses are capped at 4096 tokens.

For Ollama Cloud, set `OLLAMA_API_KEY`; cloud is the default provider. Without
`--models`, the runner uses the shortlist shown by `benchmark models --provider
cloud`. Cloud runs send the CV and job text to Ollama. Model calls use one
attempt by default; pass `--retries N` to opt into additional corrective
attempts.

Model-call entries in `output/model-calls.jsonl` include token counts and
estimated USD cost when usage and pricing are available. Costs use the Ollama
pricing snapshot dated 2026-11-18 and are estimates, not billing receipts.

Match coverage is not a model-quality score. Download sizes are not runtime RAM,
and peak memory and swap are not measured. Historical benchmark databases are
not migrated; use a new `--database` path if an existing schema is unsupported.

### Cloud Comparison (2026-11-18)

Run `20261118T104842Z-f2175339` compared three cloud models on the same CV and
three job descriptions. All nine cases completed.

| Model | Match / must-have | Rewrite verdicts (ok / reject / unclear) | Mean seconds | Estimated cost |
|---|---:|---:|---:|---:|
| DeepSeek V4.1 Flash | 49.7% / 56.8% | 67 / 2 / 0 | 25.0 | $0.0408 |
| GPT-OSS 120B | 42.8% / 58.1% | 59 / 4 / 1 | 23.0 | $0.0438 |
| Gemma 4 31B | 54.4% / 61.8% | 52 / 23 / 0 | 26.9 | $0.0639 |

DeepSeek V4.1 Flash is the default cloud model based on this comparison. Gemma
had the highest match coverage. Rewrite approvals are automated signals and
still require review.

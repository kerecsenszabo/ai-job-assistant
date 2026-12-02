# CV Generator Guide

See the [README](../README.md) for setup, PDF generation, chat and benchmarks.

## Inputs

For `job-assistant generate`, `--cv` accepts a text-based PDF or structured JSON.
When omitted, it reads the path configured by `JOB_ASSISTANT_CV_PATH`.
`--job` accepts a UTF-8 TXT file or text-based PDF. Omit it to generate the
default two-page generic machine learning engineer CV.
`--output` must end in `.pdf` and must not overwrite any input file.
Scanned PDFs require OCR before use. PDF import copies source text into the
CV schema and rejects extracted strings absent from the document after whitespace
normalization. Recognized section headings require nonempty extracted lists.
The email field is restricted to addresses found in the source (or left empty).
These checks do not detect all missing content or incorrect field/role assignment:
review the saved `*.source.json` before relying on it.

The imported JSON is an editable intermediate, not a second required input.
Reuse it for repeat exports and model comparisons to avoid repeating extraction.

[`data/cv.example.json`](../data/cv.example.json) shows the schema. It includes
contact details, summary, skills, experience, education, publications and
certifications. A summary list is joined with spaces into the single summary
string used by the generator. Optional `languages` entries contain `name` and
`proficiency`; proficiency must be explicit, never inferred. Unknown fields are
rejected.

## Tailoring and Factual Safeguards

A job description or the generic ML profile describes what to emphasize, never
new candidate facts. The job pipeline:

1. Extracts source-linked, atomic job criteria, separating required, preferred,
   responsibilities and eligibility constraints. Copied job descriptions retain
   semicolon-separated requirement boundaries; long descriptions use bounded
   chunks. Invalid extraction retries with feedback. Options still absent from
   their source quotes are discarded; at most one source-quoted general
   criterion replaces any unsupported criteria for that line. A concise warning
   is recorded in the job-analysis cache and report. Other invalid extractions
   still fail explicitly. Reparse older cached analyses with
   `--refresh-job-analysis` after this source-boundary change.
2. Matches criteria against the complete original CV. Explicit technology and
   language matches use local rules; unresolved semantic criteria use retrieved
   CV evidence and model verification. Any-of groups need one supported option;
   all-of groups need every option. Production claims need explicit production
   evidence for the named technology in work experience.
3. Computes weighted source-evidence coverage, then selects relevant skills and
   bullets while preserving chronology and context for unmatched roles. Skills
   named by supported JD requirements are promoted even when they were omitted
   from the source skills list; the selector also reserves roughly one quarter
   of the section for profile-relevant skills the JD did not mention.
4. Rewrites selected bullets and the summary with source citations. Independent
   claim review and mechanical checks reject unsupported numbers, named terms,
   ownership, scale and prototype-to-production upgrades. Rejected or unclear
   wording retains the original, with a visible warning and audit entry.
   When a proposed summary fails the mechanical checks, one focused summary-only
   retry uses the rejection reasons and cited candidate evidence. It is checked
   and reviewed by the same safeguards; if still unsupported, the original
   summary remains. Supported summaries may be retained or subtly adapted to
   the role rather than replaced wholesale.

The implementation separates shared models and request handling
(`cv_tailoring_core.py`), job extraction (`job_parsing.py`), evidence matching
(`cv_matching.py`), audited rewriting (`cv_rewriting.py`), and generic ML
selection and page packing (`generic_cv.py`). The `cv_tailoring.py` entry point
retains the existing caller-facing imports and orchestrates these stages.

Without a job, the generator ranks the CV's own evidence against the selected
target profile; it does not use a bundled job description or frozen requirement
list. It preserves at least one bullet per role, selects up to 60 source
bullets, and pairs closely related bullets within the same role and client
context. The audited rewrite stage merges each pair into a concise sentence
while preserving the facts from both sources, and rewrites the summary against
the profile. Content is then progressively reduced until the PDF fits two pages.
Both modes preserve contact details, employers, roles, dates, education,
languages, publications and certifications from the structured source.

Skill generation is evidence-backed in both modes. A curated vocabulary of
agentic AI, generative AI, LLM/RAG and ML-engineering skills is used to recognise
tools and practices already present in the summary, skills or experience text.
A concise canonical label can therefore be added when the experience supports
it, without copying an unrelated JD keyword or inventing a skill. With a JD,
supported requirement tools and practices lead the section and are mixed with
relevant off-JD skills. Without a JD, skills are ranked by the selected profile
and a curated relevance/coolness score, with derived skills linked back to their
source evidence in the report.

Built-in profiles are `generic-ml`, `ai-engineering-agentic` and
`ml-engineering-pipelines`. They change domain term weights, summary context,
and the profile identifier and fingerprint stored in the report. They do not
change the rendering schema or factual safeguards.
`--profile` is accepted only without `--job`; an actual posting remains the
primary targeting signal.

Tailoring selects up to 20 skills and 6 bullets per matched
role, with up to 2 original context bullets for unmatched roles. The targeted
layout defaults to 12pt A4 with 1.6 cm margins. The generic ML layout defaults
to 11pt A4 with 1.6 cm margins, and may use 11pt or 10pt with tighter margins if
reviewed content alone cannot fit the page limit. Explicit `--font-size` or
`--margin-cm` values disable automatic layout fallbacks. Targeted page count
depends on content.

Missing CV evidence is not proof that you lack a skill. Automated review cannot
guarantee factual accuracy. Inspect the final document before sending it.

## Outputs

Beside the requested PDF, the generator writes:

- `*.json`: the exported structured CV.
- `*.tex`: the rendered LaTeX.
- `*.report.json`: requirements, source evidence, matches, rewrite verdicts,
  warnings and timings. Generic reports also record the profile, requested and
  final page count, selection scores, exported and omitted evidence, and any
  content or layout fallbacks.
- `*.source.json`: the original extracted facts, when the input was a PDF.

The imported source JSON is saved before tailoring and PDF compilation, so it
may remain available even if a later step fails. Reusing JSON input does not
create another `*.source.json`.

The PDF uses pdflatex if installed, otherwise Tectonic. The input PDF's design
is not preserved. Generated files contain personal data and belong in `output/`.

The report's **CV-evidenced job match** is not a hiring probability and never
appears in the application CV. Required and eligibility items have weight 3;
preferred items and responsibilities have weight 1. Direct matches receive full
credit, partial matches half, and unsupported/unclear matches zero. No assessable
requirements means insufficient information. Unresolved eligibility is reported
separately. Rewriting does not change the score.

## Advanced Options

Run `uv run job-assistant generate --help` for all options.

| Option | Purpose |
|---|---|
| `--cv FILE` | Source PDF/JSON; defaults to `JOB_ASSISTANT_CV_PATH` |
| `--profile ID` | Target profile without `--job`; default `generic-ml` |
| `--model NAME` | Choose an installed Ollama model; default `granite4.2:3b` |
| `--paper-size {a4,letter}` | PDF page size; default A4 |
| `--font-size {10,11,12}` | Base LaTeX font size; default 11 generic, 12 targeted |
| `--margin-cm CM` | Uniform page margins from 0.5 to 5 cm; default 1.6 |
| `--rubric FILE` | Override weights, e.g. `{"required_weight": 4, "partial_credit": 0.25}` |
| `--job-cache DIR` | Parsed-job cache; default `output/job-requirements/` |
| `--refresh-job-analysis` | Reparse the job and refresh matching |
| `--matching-cache DIR` | Completed-match cache; default `output/cv-matches/` |
| `--refresh-matching` | Recompute matching |
| `--no-matching-cache` | Disable completed-match caching |

Rubric overrides and refresh options require `--job`. Rubric weights must be
positive and `partial_credit` must be between 0 and 1.

Job analyses are shared across CV edits and models for a consistent rubric.
Repeated headings and soft-wrapped lines are normalized before extraction;
known benefits sections are excluded. Labeled requirements and responsibilities
must be covered, and obvious word-by-word or non-technology criteria are rejected
rather than scored. Existing job-analysis caches created before these parsing changes
require `--refresh-job-analysis`.
Matching-cache keys include the CV, job, parsed criteria, rubric, installed model
digest, inference settings and analysis version. Changed inputs invalidate
matching; rewriting still runs. Corrupt/incompatible records require explicit
refresh rather than silent reuse. Cached matches contain personal data.

## Benchmarks

Use `uv run job-assistant benchmark models`, `benchmark run`, or `benchmark report`.
Run `uv run job-assistant benchmark run --help` for workload options.
The default database is `output/benchmarks.sqlite`. `benchmark run` reads the
CV configured by `JOB_ASSISTANT_CV_PATH` when `--cv` is omitted.

The benchmark runner compares tailoring, not PDF compilation. It reuses parsed
job criteria but recomputes matching for each case. Benchmark model responses
are capped at 4096 tokens to limit excessively long responses. Add `--repeat 2`
for repeated runs, multiple paths after `--jobs` for cross-job comparisons, or `--database`
for a different SQLite file. Use the same `--database` path for both `run` and
`report`; `report` defaults to the latest run, or accepts `--run-id`.
If a job-analysis cache is stale, use `benchmark run --refresh-job-analysis`
to reparse each job once and share its updated analysis across models.
`--pull` downloads missing models.
For Ollama Cloud, set `OLLAMA_API_KEY`, add `--cloud`, and optionally choose
models with `--models`. The default cloud shortlist is shown by
`benchmark models --cloud`; cloud runs skip local model downloads and write the
same complete CV outputs and rewrite audits to the benchmark database. Cloud
runs send the CV and job descriptions to Ollama for processing.
When `--cloud` is explicitly enabled, `generate`, `chat`, and
`diagnose-cloud` default to `deepseek-v4.1-flash:cloud`. Local inference keeps
`granite4.2:3b` as its default.
`--refresh-job-analysis` reparses each job once before sharing its analysis
across models. `--no-retries` limits each model call to one attempt and skips
the summary recovery call.
New benchmark model-call entries in `output/model-calls.jsonl` include input,
cached-input and output token counts, benchmark run/model/job IDs, and estimated
USD cost where provider usage and a known rate are available. The estimates use
the Ollama price snapshot dated 2026-11-18 and include a rate tier and status;
they are not billing receipts. Existing log lines are unchanged.
When benchmarking a PDF, the first model imports it once and saves the extracted
facts as `<run-id>.source.json` beside the database.

Compare factual fidelity and useful wording alongside latency, failures,
model calls and rewrite verdicts. The report shows pass counts, mean successful
runtime, match/must-have coverage, accepted/rejected/unclear rewrites, model calls
and matching/rewriting stage times. Full CV outputs and audits remain in SQLite.
Keyword-overlap and output-diversity metrics are no longer part of the benchmark.
Match coverage is not a model-quality score. Model download sizes are not runtime
RAM; the 20,000-token context, runtime buffers and OS need additional memory.
Peak RAM and swap are not measured.

Only the current benchmark schema is supported. Historical databases are kept
as archives, not automatically migrated. If a chosen database has an unsupported
schema, use a new path, for example `--database output/benchmarks-new.sqlite`,
for both run and report. The former `output/model-benchmarks.sqlite` is not used
by default.

### Cloud model comparison (2026-11-18)

Run `20261118T104842Z-f2175339` compared DeepSeek V4.1 Flash, GPT-OSS 120B and
Gemma 4 31B across the same CV and Sanofi, HCLTech and Maisa jobs. Job analyses
were refreshed and retries disabled. All 9 model/job cases completed.

| Model | Match / must-have | Rewrites accepted / rejected / unclear | Mean seconds | Estimated cost |
|---|---:|---:|---:|---:|
| DeepSeek V4.1 Flash | 49.7% / 56.8% | 67 / 2 / 0 | 25.0 | $0.0408 |
| GPT-OSS 120B | 42.8% / 58.1% | 59 / 4 / 1 | 23.0 | $0.0438 |
| Gemma 4 31B | 54.4% / 61.8% | 52 / 23 / 0 | 26.9 | $0.0639 |

DeepSeek V4.1 Flash is the default cloud model from this comparison because it
had the lowest estimated cost and fewest rejected or unclear rewrite verdicts.
Gemma had the highest match coverage. Coverage is evidence-to-requirement
matching, not a model-quality score, and automated rewrite approvals still need
human review. Cost estimates use the [Ollama pricing snapshot](https://ollama.com/pricing)
checked on 2026-11-18; they are not billing receipts.

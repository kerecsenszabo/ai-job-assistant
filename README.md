# AI Job Assistant

[![CI](https://github.com/kerecsenszabo/ai-job-assistant/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/kerecsenszabo/ai-job-assistant/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

Generate and tailor two-page CVs from a PDF or JSON source, chat with your CV
and job descriptions, and compare available LLMs. Generation uses Ollama Cloud
with DeepSeek by default. Select `--provider local` to run a local model instead.

## Quick Start

Requires Python 3.12+, [uv](https://docs.astral.sh/uv/), Ollama, and Tectonic or
pdflatex. The project is tested on Python 3.12, 3.13 and 3.14. On macOS:

```bash
brew install uv ollama tectonic
uv python install 3.14
uv sync
```

Start Ollama in a separate terminal:

```bash
ollama serve
```

Then download a local model if you plan to use local processing:

```bash
ollama pull granite4.2:3b
```

Configure the private CV used by `generate` and `benchmark`:

```bash
cp -n .env.example .env
# Edit .env and set JOB_ASSISTANT_CV_PATH to your CV PDF or JSON file.
```

Pass `--cv PATH` to use a different source for one run. A two-page generic CV
can then be generated with:

```bash
uv run job-assistant generate --output output/cv.pdf
```

PDF export may also download TeX resources.

## Usage

Place a job description at `data/job_descriptions/target.txt` (create the
directory if needed), then tailor the CV:

```bash
uv run job-assistant generate \
  --job data/job_descriptions/target.txt \
  --output output/target-cv.pdf
```

Omit `--job` for a generic CV. Use `--profile` to choose
`ai-engineering-agentic` or `ml-engineering-pipelines` instead of the default
`generic-ml` profile.

Chat is a thin local client over Lifemem's document knowledge base. Install
Lifemem, remember your CV and job descriptions once, then chat with page-cited
answers:

```bash
lifemem career sync --cv /path/to/private/cv.json \
  --jobs data/job_descriptions --reports output
uv run job-assistant chat
```

`LIFEMEM_EXPOSE_SENSITIVITY` applies (CVs and reports are private by default).
Use `LIFEMEM_BIN` if the `lifemem` executable is not on `PATH`. The legacy
Chroma/embedding indexing path has been removed. The assistant remains optional for Lifemem:
`generate` attempts to register its report and log a private `cv_generated`
event, but generation still succeeds when Lifemem is absent.

Compare models on the tailoring workload:

```bash
uv run job-assistant benchmark models
uv run job-assistant benchmark run \
  --jobs data/job_descriptions/target.txt \
  --models granite4.2:3b qwen3.5:2b --pull
uv run job-assistant benchmark report
```

Cloud processing is the default. Set `OLLAMA_API_KEY`; the default model is
`deepseek-v4.1-flash:1214`. Cloud requests send the selected CV and job text
to Ollama.

```bash
export OLLAMA_API_KEY="your-key"
uv run job-assistant generate --output output/cloud-cv.pdf
```

## Choose a Model

Run `uv run job-assistant models` to see the active provider, defaults, and
available models. The default provider is cloud. Use `--provider local` to run
a local model; `--cloud` remains a shortcut for cloud processing.

The cloud default is `deepseek-v4.1-flash:1214` and requires `OLLAMA_API_KEY`.
The local default is `granite4.2:3b`. Override either default in `.env` without
changing the command line:

```bash
JOB_ASSISTANT_PROVIDER=cloud
JOB_ASSISTANT_MODEL=qwen3.5:2b
JOB_ASSISTANT_CLOUD_MODEL=gemma4:31b-cloud
```

An explicit `--model` wins for that run. Local processing is selected explicitly
with `--provider local` or `JOB_ASSISTANT_PROVIDER=local`.

Use `uv run job-assistant diagnose-cloud` to test the cloud connection. Run any
command with `--help` for its full options.

## Review Before Use

Generation writes the requested PDF plus `.json`, `.tex`, and `.report.json`
files, and saves `.source.json` when importing a PDF. The tool preserves source
facts and checks rewrites, but automated review cannot guarantee accuracy.
Inspect the generated CV and report before sending it.

Keep personal CVs in a private location. Generated files belong in `output/`
and job descriptions in `data/job_descriptions/`; these paths are gitignored.
Chat state lives in Lifemem under `~/.lifemem/` (override with `LIFEMEM_HOME`).

## Documentation

- [CV generator guide](docs/cv-generator.md): input formats, safeguards,
  outputs, advanced options, and benchmarks.
- [Example CV schema](data/cv.example.json)

Run `uv run pytest` for the test suite.

## Governance and transparency

- [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md)
- [Transparency](TRANSPARENCY.md): who built what, with which model, and what was verified
- [Lifemem](https://github.com/kerecsenszabo/lifemem): personal memory, MCP and document KB

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

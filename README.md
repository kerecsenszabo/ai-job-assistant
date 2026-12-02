# AI Job Assistant

Generate and tailor two-page CVs from a PDF or JSON source, chat with your CV
and job descriptions, and compare local or cloud LLMs. Processing runs locally by
default; documents reach Ollama Cloud only when you choose
`--provider cloud`, `--cloud`, or a configured cloud default.

## Quick Start

Requires Python 3.14, [uv](https://docs.astral.sh/uv/), Ollama, and Tectonic or
pdflatex. On macOS:

```bash
brew install uv ollama tectonic
uv python install 3.14
uv sync --python 3.14
```

Start Ollama in a separate terminal:

```bash
ollama serve
```

Then download the default model:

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

The first run downloads the chat embedding model; PDF export may also download
TeX resources.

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

Index a CV and job descriptions, then chat with them:

```bash
uv run job-assistant chat \
  --cv /path/to/private/cv.pdf \
  --jobs data/job_descriptions/target.txt

# Reuse the existing index
uv run job-assistant chat
```

Compare models on the tailoring workload:

```bash
uv run job-assistant benchmark models
uv run job-assistant benchmark run \
  --jobs data/job_descriptions/target.txt \
  --models granite4.2:3b qwen3.5:2b --pull
uv run job-assistant benchmark report
```

To use Ollama Cloud, set `OLLAMA_API_KEY` and add `--cloud`. The default cloud
model is `deepseek-v4.1-flash:cloud`; cloud requests send the selected CV and
job text to Ollama.

```bash
export OLLAMA_API_KEY="your-key"
uv run job-assistant generate --cloud --output output/cloud-cv.pdf
```

## Choose a Model

Run `uv run job-assistant models` to see the active provider, defaults, and
suggested local and cloud models. Choose the provider explicitly with
`--provider local` or `--provider cloud`; `--cloud` remains a shortcut.

The local default is `granite4.2:3b`. The cloud default is
`deepseek-v4.1-flash:cloud` and requires `OLLAMA_API_KEY`. Override either
default in `.env` without changing the command line:

```bash
JOB_ASSISTANT_PROVIDER=local
JOB_ASSISTANT_MODEL=qwen3.5:2b
JOB_ASSISTANT_CLOUD_MODEL=gemma4:31b-cloud
```

An explicit `--model` wins for that run. Cloud selections still need an
explicit `--provider cloud`, `--cloud`, or `JOB_ASSISTANT_PROVIDER=cloud`.

Use `uv run job-assistant diagnose-cloud` to test the cloud connection. Run any
command with `--help` for its full options.

## Review Before Use

Generation writes the requested PDF plus `.json`, `.tex`, and `.report.json`
files, and saves `.source.json` when importing a PDF. The tool preserves source
facts and checks rewrites, but automated review cannot guarantee accuracy.
Inspect the generated CV and report before sending it.

Keep personal CVs in a private location. Generated files belong in `output/`,
job descriptions in `data/job_descriptions/`, and the local chat index in
`chroma_db/`; these paths are gitignored.

## Documentation

- [CV generator guide](docs/cv-generator.md): input formats, safeguards,
  outputs, advanced options, and benchmarks.
- [Example CV schema](data/cv.example.json)

Run `uv run pytest` for the test suite.

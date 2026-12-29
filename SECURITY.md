# Security Policy

AI Job Assistant handles personal CVs and job-search data, so security reports are taken
seriously.

## Supported versions

| Version | Supported |
|---|---|
| 0.3.x | yes |

## Reporting a vulnerability

Please **do not open a public issue**. Use GitHub's private vulnerability reporting:
go to the [Security tab](https://github.com/kerecsenszabo/ai-job-assistant/security) and
choose **Report a vulnerability**.

Include the affected version (`job-assistant --version`), operating system, reproduction
steps, impact and any suggested fix. Do not attach real CVs, job descriptions, generated
reports, credentials or other personal data — reproduce with synthetic examples.

You can expect an initial response within about a week. Coordinated disclosure is
appreciated; credit will be given in release notes unless you prefer otherwise.

## Scope

In scope:

- the `ai-job-assistant` package, CLI, model prompting and generated artifacts
- the optional Lifemem CLI client (command construction, error handling, exposure policy)
- credential handling, local files and caches, and accidental inclusion of secrets in
  prompts or artifacts
- prompt-injection pathways in documents, job descriptions or Lifemem snippets

Out of scope:

- the security of the model provider selected by the user
- data the user deliberately shares with a model provider or a third-party job site
- anything requiring an attacker to already have local read access to the user's files
- Lifemem itself (report Lifemem issues in the Lifemem repository)

## Security model in one paragraph

AI Job Assistant is a local CLI. It reads a private CV source and job description supplied
by the user, sends prompts only to the configured Ollama endpoint/provider, and writes
generated files to paths the user chooses. Real data lives outside git. Chat delegates
retrieval to Lifemem's local CLI (`lifemem kb search --json`), which applies
`LIFEMEM_EXPOSE_SENSITIVITY` and keeps CVs/reports private by default. Report registration
is best-effort and does not block generation. Secret-shaped values are rejected by
Lifemem writes, and this repository's privacy scan checks tracked files on every push.
No credentials belong in prompts, outputs, source files or issues.

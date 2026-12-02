"""Choose an Ollama provider and model without hunting through each command."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass

LOCAL_DEFAULT_MODEL = "granite4.2:3b"
CLOUD_DEFAULT_MODEL = "deepseek-v4.1-flash:cloud"

PROVIDERS = ("local", "cloud")
PROVIDER_ENV = "JOB_ASSISTANT_PROVIDER"
LOCAL_MODEL_ENV = "JOB_ASSISTANT_MODEL"
CLOUD_MODEL_ENV = "JOB_ASSISTANT_CLOUD_MODEL"

DEFAULT_MODELS = {
    "local": LOCAL_DEFAULT_MODEL,
    "cloud": CLOUD_DEFAULT_MODEL,
}
DEFAULT_MODEL_ENVS = {
    "local": LOCAL_MODEL_ENV,
    "cloud": CLOUD_MODEL_ENV,
}


@dataclass(frozen=True)
class ModelOption:
    """One suggested model and the reason someone might choose it."""

    name: str
    tier: str
    description: str


LOCAL_MODELS = (
    ModelOption(
        LOCAL_DEFAULT_MODEL,
        "baseline",
        "Recommended default: reliable structured CV output on a modest laptop.",
    ),
    ModelOption(
        "qwen3.5:2b",
        "challenger",
        "Low-memory option; may need more retries for structured output.",
    ),
    ModelOption(
        "qwen3.5:4b",
        "challenger",
        "Larger local option for machines with more memory.",
    ),
    ModelOption(
        "granite4.1:3b",
        "baseline",
        "Previous-generation fallback if the current default is unavailable.",
    ),
)

CLOUD_MODELS = (
    ModelOption(
        CLOUD_DEFAULT_MODEL,
        "baseline",
        "Recommended cloud default: strong results at the lowest observed cost.",
    ),
    ModelOption(
        "gemma4:31b-cloud",
        "challenger",
        "Highest match coverage in the recorded comparison; higher estimated cost.",
    ),
    ModelOption(
        "gpt-oss:120b-cloud",
        "challenger",
        "Alternative reasoning model; useful when comparing rewrite quality.",
    ),
)


def default_model(provider: str) -> str:
    """Return the configured or built-in default for *provider*."""
    if provider not in DEFAULT_MODELS:
        raise ValueError(
            f"Unknown provider {provider!r}. Choose one of: {', '.join(PROVIDERS)}."
        )
    configured = os.environ.get(DEFAULT_MODEL_ENVS[provider], "").strip()
    return configured or DEFAULT_MODELS[provider]


def selected_provider(requested: str | None = None, *, cloud: bool = False) -> str:
    """Resolve CLI and environment provider settings."""
    if cloud and requested == "local":
        raise ValueError("--cloud conflicts with --provider local; choose one.")
    provider = "cloud" if cloud else requested
    provider = (provider or os.environ.get(PROVIDER_ENV, "")).strip().lower()
    provider = provider or "local"
    if provider not in PROVIDERS:
        raise ValueError(
            f"Unknown model provider {provider!r}. Choose local or cloud."
        )
    return provider


def add_provider_arguments(
    parser: argparse.ArgumentParser,
    *,
    cloud_help: str = "Shortcut for --provider cloud",
) -> None:
    """Add the shared provider controls to a command parser."""
    group = parser.add_argument_group("model provider")
    group.add_argument(
        "--provider",
        choices=PROVIDERS,
        help=f"Run with local Ollama or Ollama Cloud (default: {PROVIDER_ENV} or local)",
    )
    group.add_argument("--cloud", action="store_true", help=cloud_help)


def add_model_arguments(parser: argparse.ArgumentParser) -> None:
    """Add provider and single-model selection to a workflow parser."""
    add_provider_arguments(parser)
    parser.add_argument(
        "--model",
        help=(
            f"Model name (defaults: {LOCAL_DEFAULT_MODEL} local, "
            f"{CLOUD_DEFAULT_MODEL} cloud; override with {LOCAL_MODEL_ENV} "
            f"or {CLOUD_MODEL_ENV})"
        ),
    )


def resolve_model_selection(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser | None = None,
) -> tuple[str, str]:
    """Populate ``args.provider``, ``args.cloud`` and ``args.model``."""
    requested_provider = getattr(args, "provider", None)
    cloud = bool(getattr(args, "cloud", False))
    try:
        provider = selected_provider(requested_provider, cloud=cloud)
        model = getattr(args, "model", None) or default_model(provider)
    except ValueError as exc:
        if parser is not None:
            parser.error(str(exc))
        raise
    args.provider = provider
    args.cloud = provider == "cloud"
    args.model = model
    return provider, model


def _provider_models(provider: str) -> tuple[ModelOption, ...]:
    return CLOUD_MODELS if provider == "cloud" else LOCAL_MODELS


def configuration_payload(provider: str) -> dict:
    """Describe selected and optional models for display or scripting."""
    return {
        "selected": {
            "provider": provider,
            "model": default_model(provider),
        },
        "defaults": {
            "provider": selected_provider(),
            "local": default_model("local"),
            "cloud": default_model("cloud"),
        },
        "options": {
            name: [asdict(option) for option in _provider_models(name)]
            for name in PROVIDERS
        },
        "environment": {
            "provider": PROVIDER_ENV,
            "local_model": LOCAL_MODEL_ENV,
            "cloud_model": CLOUD_MODEL_ENV,
        },
    }


def show_configuration(provider: str) -> None:
    """Print a concise model picker with defaults and copyable commands."""
    print("Model configuration")
    print()
    print(f"Selected provider: {provider}")
    print(f"Selected model:    {default_model(provider)}")
    print()
    print("Defaults (used when --provider or --model is omitted)")
    print(f"  local  {default_model('local')}")
    print(f"  cloud  {default_model('cloud')}")
    print()
    for name, heading in (
        ("local", "Suggested local models"),
        ("cloud", "Suggested cloud models"),
    ):
        print(heading)
        for option in _provider_models(name):
            default = " (default)" if option.name == default_model(name) else ""
            print(f"  {option.name}{default}")
            print(f"    {option.description}")
        print()
    key_state = "set" if os.environ.get("OLLAMA_API_KEY") else "not set"
    print(f"OLLAMA_API_KEY: {key_state}")
    print()
    print("Examples")
    print("  job-assistant generate --output output/local-cv.pdf")
    print(
        "  job-assistant generate --provider cloud --output output/cloud-cv.pdf"
    )
    print("  job-assistant chat --provider local --model qwen3.5:2b")
    print("  (any installed Ollama model can be named with --model)")
    print()
    print("Optional defaults in .env")
    print(f"  {PROVIDER_ENV}=local")
    print(f"  {LOCAL_MODEL_ENV}={LOCAL_DEFAULT_MODEL}")
    print(f"  {CLOUD_MODEL_ENV}={CLOUD_DEFAULT_MODEL}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="job-assistant models",
        description="Show the selected provider, defaults, and suggested models.",
    )
    add_provider_arguments(parser)
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the same configuration as machine-readable JSON",
    )
    args = parser.parse_args(argv)
    provider = selected_provider(args.provider, cloud=args.cloud)
    if args.json:
        print(json.dumps(configuration_payload(provider), indent=2))
    else:
        show_configuration(provider)

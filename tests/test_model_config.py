import argparse
import json

import pytest

from assistant import model_config


def resolve(*arguments, model=None):
    parser = argparse.ArgumentParser()
    model_config.add_model_arguments(parser)
    args = parser.parse_args(arguments)
    args.model = model
    provider, selected = model_config.resolve_model_selection(args)
    return provider, selected, args


def test_both_providers_have_shared_defaults(monkeypatch):
    monkeypatch.delenv(model_config.PROVIDER_ENV, raising=False)
    monkeypatch.delenv(model_config.LOCAL_MODEL_ENV, raising=False)
    monkeypatch.delenv(model_config.CLOUD_MODEL_ENV, raising=False)

    assert model_config.default_model("local") == "granite4.2:3b"
    assert model_config.default_model("cloud") == "deepseek-v4.1-flash:cloud"

    provider, selected, args = resolve()
    assert (provider, selected, args.cloud) == (
        "cloud",
        "deepseek-v4.1-flash:cloud",
        True,
    )

    provider, selected, args = resolve("--provider", "local")
    assert (provider, selected, args.cloud) == (
        "local",
        "granite4.2:3b",
        False,
    )


def test_environment_can_set_provider_and_separate_model_defaults(monkeypatch):
    monkeypatch.setenv(model_config.PROVIDER_ENV, "cloud")
    monkeypatch.setenv(model_config.LOCAL_MODEL_ENV, "local-alt:3b")
    monkeypatch.setenv(model_config.CLOUD_MODEL_ENV, "cloud-alt:cloud")

    assert model_config.default_model("local") == "local-alt:3b"
    assert model_config.default_model("cloud") == "cloud-alt:cloud"
    provider, selected, args = resolve()
    assert (provider, selected, args.cloud) == ("cloud", "cloud-alt:cloud", True)

    provider, selected, args = resolve(
        "--provider", "local", model="explicit:1b"
    )
    assert (provider, selected, args.cloud) == ("local", "explicit:1b", False)


def test_local_and_cloud_provider_flags_cannot_conflict():
    with pytest.raises(ValueError, match="conflicts"):
        model_config.selected_provider("local", cloud=True)


def test_benchmark_uses_the_shared_provider_selection(monkeypatch):
    from assistant import model_benchmark

    monkeypatch.setenv(model_config.PROVIDER_ENV, "cloud")
    args = model_benchmark.parse_args(
        [
            "run",
            "--cv",
            "cv.json",
            "--jobs",
            "job.txt",
            "--provider",
            "local",
        ]
    )
    assert (args.provider, args.cloud, args.model) == (
        "local",
        False,
        model_config.default_model("local"),
    )


def test_models_command_prints_machine_readable_configuration(
    monkeypatch, capsys
):
    monkeypatch.delenv(model_config.PROVIDER_ENV, raising=False)
    monkeypatch.delenv(model_config.CLOUD_MODEL_ENV, raising=False)
    model_config.main(["--provider", "cloud", "--json"])

    payload = json.loads(capsys.readouterr().out)
    assert payload["selected"] == {
        "provider": "cloud",
        "model": "deepseek-v4.1-flash:cloud",
    }
    assert payload["defaults"] == {
        "provider": "cloud",
        "local": "granite4.2:3b",
        "cloud": "deepseek-v4.1-flash:cloud",
    }
    assert payload["options"]["cloud"][0]["name"] == payload["selected"]["model"]


def test_models_command_lists_both_choices_without_exposing_the_key(
    monkeypatch, capsys
):
    monkeypatch.delenv(model_config.PROVIDER_ENV, raising=False)
    monkeypatch.setenv("OLLAMA_API_KEY", "do-not-print-this")
    model_config.main([])

    output = capsys.readouterr().out
    assert "Selected provider: cloud" in output
    assert "Suggested local models" in output
    assert "Suggested cloud models" in output
    assert model_config.LOCAL_DEFAULT_MODEL in output
    assert model_config.CLOUD_DEFAULT_MODEL in output
    assert "OLLAMA_API_KEY: set" in output
    assert "do-not-print-this" not in output

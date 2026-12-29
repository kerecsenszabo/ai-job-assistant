import subprocess
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from assistant import chat, cli


@pytest.mark.parametrize(
    "command,module,arguments",
    [
        (
            "generate",
            "assistant.cv_generator",
            [
                "--cv",
                "my cv.pdf",
                "--job",
                "job.txt",
                "--output",
                "out.pdf",
                "--model",
                "local",
            ],
        ),
        (
            "chat",
            "assistant.chat",
            ["--cv", "cv.pdf", "--jobs", "first.txt", "second.pdf"],
        ),
        (
            "benchmark",
            "assistant.model_benchmark",
            [
                "run",
                "--cv",
                "cv.pdf",
                "--jobs",
                "job.txt",
                "--models",
                "first",
                "second",
            ],
        ),
        ("generate", "assistant.cv_generator", ["--help"]),
        ("chat", "assistant.chat", ["--help"]),
        ("benchmark", "assistant.model_benchmark", ["--help"]),
    ],
)
def test_unified_commands_forward_arguments_unchanged(
    monkeypatch, command, module, arguments
):
    handler = Mock()
    imports = []
    monkeypatch.setattr(
        cli,
        "import_module",
        lambda name: imports.append(name) or SimpleNamespace(main=handler),
    )
    cli.main([command, *arguments])
    assert imports == [module]
    handler.assert_called_once_with(arguments)


def test_main_help_does_not_import_workflows(monkeypatch, capsys):
    monkeypatch.setattr(
        cli, "import_module", lambda name: pytest.fail("Imported workflow")
    )
    with pytest.raises(SystemExit) as exc:
        cli.main(["--help"])
    assert exc.value.code == 0
    output = capsys.readouterr().out
    assert all(command in output for command in cli.COMMANDS)


@pytest.mark.parametrize("arguments", [[], ["invalid"]])
def test_command_is_required_and_valid(arguments):
    with pytest.raises(SystemExit) as exc:
        cli.main(arguments)
    assert exc.value.code == 2


@pytest.mark.parametrize(
    "error",
    [
        FileNotFoundError("Missing CV"),
        ValueError("Invalid CV"),
        subprocess.CalledProcessError(1, ["tectonic", "cv.tex"]),
    ],
)
def test_user_errors_are_reported_without_traceback(monkeypatch, capsys, error):
    handler = Mock(side_effect=error)
    monkeypatch.setattr(
        cli, "import_module", lambda name: SimpleNamespace(main=handler)
    )
    with pytest.raises(SystemExit) as exc:
        cli.main(["generate"])
    assert exc.value.code == 1
    assert capsys.readouterr().err == f"Error: {error}\n"


def test_unexpected_errors_are_not_hidden(monkeypatch):
    handler = Mock(side_effect=RuntimeError("Unexpected failure"))
    monkeypatch.setattr(
        cli, "import_module", lambda name: SimpleNamespace(main=handler)
    )
    with pytest.raises(RuntimeError, match="Unexpected failure"):
        cli.main(["generate"])


@pytest.mark.parametrize("command", ["generate", "chat", "benchmark"])
def test_public_command_help_uses_product_name(command, capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main([command, "--help"])
    assert exc.value.code == 0
    assert f"usage: job-assistant {command}" in capsys.readouterr().out


@pytest.mark.parametrize("command", ["generate", "chat", "benchmark"])
def test_public_commands_reject_unknown_options(command, capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main([command, "--unsupported-option"])
    assert exc.value.code == 2
    assert "error:" in capsys.readouterr().err


def test_chat_requires_lifemem(monkeypatch, capsys):
    monkeypatch.setattr(chat.lifemem_kb, "executable", lambda: None)
    with pytest.raises(SystemExit) as exc:
        chat.main([])
    assert exc.value.code == 2
    assert "Lifemem is not installed" in capsys.readouterr().err


def test_chat_rejects_retired_indexing_options(capsys):
    with pytest.raises(SystemExit) as exc:
        chat.main(["--cv", "cv.pdf"])
    assert exc.value.code == 2
    assert "unrecognized arguments" in capsys.readouterr().err


@pytest.fixture
def chat_dependencies(monkeypatch):
    from assistant import rag_chain

    ask = Mock(return_value="Source-grounded answer")
    monkeypatch.setattr(chat.lifemem_kb, "executable", lambda: "lifemem")
    monkeypatch.setattr(rag_chain, "ask", ask)
    return ask


def test_chat_queries_lifemem_and_opens_session(monkeypatch, chat_dependencies):
    ask = chat_dependencies
    questions = iter(["What does the job require?", "exit"])
    monkeypatch.setattr(chat.Prompt, "ask", lambda *args: next(questions))
    chat.main(["--model", "chosen-model"])
    ask.assert_called_once_with(
        "What does the job require?", model="chosen-model", cloud=True
    )


@pytest.mark.parametrize("interrupt", [EOFError, KeyboardInterrupt])
def test_chat_exits_cleanly_on_terminal_interrupt(
    monkeypatch, chat_dependencies, interrupt
):
    ask = chat_dependencies
    monkeypatch.setattr(chat.Prompt, "ask", Mock(side_effect=interrupt))
    cli.main(["chat"])
    ask.assert_not_called()

"""Chat locally with the CVs, job descriptions and reports remembered by Lifemem."""

import argparse

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt

from assistant import lifemem_kb
from assistant.model_config import add_model_arguments, resolve_model_selection

console = Console()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="job-assistant chat",
        description=__doc__,
    )
    add_model_arguments(parser)
    args = parser.parse_args(argv)
    resolve_model_selection(args, parser)
    if lifemem_kb.executable() is None:
        parser.error(
            "Lifemem is not installed. Install lifemem and run `lifemem career sync` "
            "first, or set LIFEMEM_BIN to its executable."
        )

    from assistant.rag_chain import ask

    console.print(
        Panel.fit(
            "[bold cyan]AI Job Assistant[/bold cyan] — CV & Job Chat\n"
            "Type [yellow]exit[/yellow] or [yellow]quit[/yellow] to stop.",
            border_style="cyan",
        )
    )

    console.print(
        "[dim]Retrieves page-cited evidence from Lifemem "
        "(LIFEMEM_EXPOSE_SENSITIVITY applies).[/dim]\n"
    )

    while True:
        try:
            question = Prompt.ask("\n[bold green]You[/bold green]")
        except (KeyboardInterrupt, EOFError):
            break

        if question.strip().lower() in {"exit", "quit", "q"}:
            break

        console.print("\n[bold blue]Assistant[/bold blue]")
        try:
            with console.status("[dim]Thinking...[/dim]", spinner="dots"):
                ask_options = {"model": args.model}
                if args.cloud:
                    ask_options["cloud"] = True
                response = ask(question, **ask_options)
        except (lifemem_kb.LifememUnavailable, RuntimeError) as exc:
            console.print(f"[red]{exc}[/red]")
            continue

        console.print(Panel(response, border_style="blue", padding=(0, 1)))

    console.print("\n[dim]Bye![/dim]")

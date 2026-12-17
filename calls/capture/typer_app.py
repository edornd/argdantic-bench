"""Toy Typer app for the capture. Same tree as the other toy apps."""

from enum import StrEnum
from typing import Annotated

import typer

app = typer.Typer(name="toy")


class Mode(StrEnum):
    """The toy modes."""

    a = "a"
    b = "b"


@app.command()
def run(name: Annotated[str, typer.Option()], count: int = 1, mode: Mode = Mode.a) -> None:
    """Run the toy."""
    print(f"{name} {count} {mode.value}")


@app.command()
def other() -> None:
    """Fail on purpose."""
    typer.echo("the toy failed", err=True)
    raise typer.Exit(1)


if __name__ == "__main__":
    app()

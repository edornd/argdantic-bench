"""Toy argdantic app for the capture. Same tree as the other toy apps."""

from typing import Literal

from argdantic import App, CommandError

app = App("toy")


@app.command
def run(name: str, count: int = 1, mode: Literal["a", "b"] = "a") -> str:
    """Run the toy."""
    return f"{name} {count} {mode}"


@app.command
def other() -> None:
    """Fail on purpose."""
    raise CommandError("TOY_FAILED", "the toy failed")


if __name__ == "__main__":
    app()

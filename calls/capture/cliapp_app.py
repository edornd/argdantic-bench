"""Toy pydantic-settings `CliApp` app for the capture. Same tree as the other toy apps."""

from typing import Literal

from pydantic import BaseModel
from pydantic_settings import BaseSettings, CliApp, CliSubCommand


class Run(BaseModel):
    """Run the toy."""

    name: str
    count: int = 1
    mode: Literal["a", "b"] = "a"

    def cli_cmd(self) -> None:
        """Print the settings."""
        print(f"{self.name} {self.count} {self.mode}")


class Other(BaseModel):
    """Fail on purpose."""

    def cli_cmd(self) -> None:
        """Fail."""
        raise RuntimeError("the toy failed")


class Toy(BaseSettings, cli_prog_name="toy"):
    """The toy CLI."""

    run: CliSubCommand[Run]
    other: CliSubCommand[Other]

    def cli_cmd(self) -> None:
        """Run the chosen subcommand."""
        CliApp.run_subcommand(self)


if __name__ == "__main__":
    CliApp.run(Toy)

import ast
from pathlib import Path

import lab_backend

_FORBIDDEN = {"argdantic", "typer", "pydantic_settings"}


def _imported_roots(path: Path) -> set[str]:
    roots = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            roots.add(node.module.split(".")[0])
    return roots


def test_backend_does_not_import_a_cli_library() -> None:
    package = Path(lab_backend.__file__).parent

    imported = set().union(*(_imported_roots(path) for path in package.rglob("*.py")))

    assert imported & _FORBIDDEN == set()

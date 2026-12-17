import ast
from pathlib import Path

import lab_backend

_FORBIDDEN = {"argdantic", "typer", "pydantic_settings"}


_ALLOWED_LOCAL = {
    "errors": set(),
    "config": set(),
    "runs": {"config", "errors"},
    "data": {"errors"},
    "fixtures": {"config", "data", "errors", "runs"},
    "__init__": {"config", "data", "errors", "fixtures", "runs"},
}


def _imported(path: Path) -> set[str]:
    names = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module)
    return names


def _imported_roots(path: Path) -> set[str]:
    return {name.split(".")[0] for name in _imported(path)}


def test_backend_does_not_import_a_cli_library() -> None:
    package = Path(lab_backend.__file__).parent

    imported = set().union(*(_imported_roots(path) for path in package.rglob("*.py")))

    assert imported & _FORBIDDEN == set()


def test_modules_import_only_what_the_layout_allows() -> None:
    package = Path(lab_backend.__file__).parent

    local = {
        path.stem: {name.removeprefix("lab_backend.") for name in _imported(path) if name.startswith("lab_backend.")}
        for path in package.glob("*.py")
    }

    assert local == _ALLOWED_LOCAL

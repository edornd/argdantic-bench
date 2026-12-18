import ast
import sys
from pathlib import Path

import lab_tasks

_ALLOWED_ROOTS = {"lab_backend", "lab_tasks", "pydantic"}


def _imported_roots(path: Path) -> set[str]:
    names = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module)
    return {name.split(".")[0] for name in names}


def test_package_imports_only_the_backend_pydantic_and_the_standard_library() -> None:
    package = Path(lab_tasks.__file__).parent

    roots = set().union(*(_imported_roots(path) for path in package.rglob("*.py")))

    assert roots - set(sys.stdlib_module_names) <= _ALLOWED_ROOTS

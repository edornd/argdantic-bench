import ast
import sys
from pathlib import Path

import lab_calls

_ALLOWED_LOCAL: dict[str, set[str]] = {
    "record": set(),
    "wrapper": {"record"},
    "classify": {"record"},
    "__init__": {"classify", "record", "wrapper"},
}


def _imported(path: Path) -> set[str]:
    names = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level > 0:
            names.add("lab_calls." + (node.module or "."))
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
    return names


def test_package_imports_only_the_standard_library() -> None:
    package = Path(lab_calls.__file__).parent

    roots = {name.split(".")[0] for path in package.rglob("*.py") for name in _imported(path)}

    assert roots - set(sys.stdlib_module_names) <= {"lab_calls"}


def test_modules_import_only_what_the_layout_allows() -> None:
    package = Path(lab_calls.__file__).parent

    local = {
        path.stem: {name.removeprefix("lab_calls.") for name in _imported(path) if name.startswith("lab_calls.")}
        for path in package.glob("*.py")
    }

    assert local == _ALLOWED_LOCAL

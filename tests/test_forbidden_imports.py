"""The dependency rules, checked on the source rather than trusted: no PyTorch, LangChain or
other heavy frameworks in the app, pypdfium2 only in core/pdf.py, heavy optional packages
imported on first use."""

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = ROOT / "ragstudio"

# Each of these would multiply the install size or bring a licence problem.
FORBIDDEN = {
    "torch", "sentence_transformers", "transformers",   # ~2-5 GB; sidecar venv only
    "fitz", "pymupdf",                                   # AGPL-3.0
    "langchain", "langchain_core", "llama_index",        # huge, and they hide the parameters
    "PySide6", "PyQt5", "PyQt6",                         # 130+ MB of Qt
    "chromadb", "faiss",                                 # numpy is enough at this scale
    "sqlalchemy", "alembic",                             # hand-written migrations
    "tiktoken",                                          # wrong tokenizer for Claude anyway
}


def imports(path: Path) -> list[tuple[str, int, bool]]:
    """(top-level module, line, at module level?) for every import in a file."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    module_level = {id(node) for node in tree.body}
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found += [(alias.name.split(".")[0], node.lineno, id(node) in module_level) for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            found.append((node.module.split(".")[0], node.lineno, id(node) in module_level))
    return found


def sources() -> list[Path]:
    return sorted(PACKAGE.rglob("*.py")) + [ROOT / "RAG Studio.pyw"]


class TestForbiddenImports:
    def test_no_forbidden_module_is_imported(self):
        offenders = [f"{path.relative_to(ROOT)}:{line} {module}"
                     for path in sources() for module, line, _ in imports(path) if module in FORBIDDEN]
        assert offenders == []

    def test_requirements_do_not_list_them(self):
        names = {re.split(r"[<>=\[ ;#]", line.strip(), maxsplit=1)[0].lower().replace("-", "_")
                 for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
                 if line.strip() and not line.lstrip().startswith("#")}
        assert names & {name.lower() for name in FORBIDDEN} == set()

    def test_only_pdf_module_imports_pypdfium2(self):
        allowed = PACKAGE / "core" / "pdf.py"
        offenders = [str(path.relative_to(ROOT)) for path in sources()
                     if path != allowed and any(module == "pypdfium2" for module, _, _ in imports(path))]
        assert offenders == []

    def test_heavy_optional_packages_are_imported_lazily(self):
        lazy = {"anthropic", "webview"}
        offenders = [f"{path.relative_to(ROOT)}:{line} {module}"
                     for path in sources() for module, line, top in imports(path) if module in lazy and top]
        assert offenders == []

    def test_core_does_not_import_the_web_framework(self):
        offenders = [str(path.relative_to(ROOT)) for path in (PACKAGE / "core").rglob("*.py")
                     if any(module in {"fastapi", "starlette", "uvicorn"} for module, _, _ in imports(path))]
        assert offenders == []

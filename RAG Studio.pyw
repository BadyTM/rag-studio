"""Double-click this to open RAG Studio, with no console window behind it.

This is only a launcher; the code lives in the ragstudio/ package next to it.
The .pyw extension makes Windows open it with pythonw.exe, so no console.

Double-clicking hands the file to the *system* pythonw.exe, which has none of
the dependencies, so the first thing this does is hand itself over to the
virtualenv's interpreter. The virtualenv is expected outside the project
folder, under %LOCALAPPDATA%; RAGSTUDIO_VENV overrides where to look.
"""

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def candidate_venvs() -> list[Path]:
    """Where to look for the interpreter, best first."""
    places = []
    override = os.environ.get("RAGSTUDIO_VENV")
    if override:
        places.append(Path(override))
    local = os.environ.get("LOCALAPPDATA")
    if local:
        places.append(Path(local) / "RagStudio" / "venv")
    places.append(HERE / ".venv")
    return places


def find_pythonw() -> Path | None:
    for venv in candidate_venvs():
        interpreter = venv / "Scripts" / "pythonw.exe"
        if interpreter.exists():
            return interpreter
    return None


def show_error(title: str, message: str) -> None:
    """A message box: with no console there is nowhere else for an error to go."""
    try:
        import ctypes

        ctypes.windll.user32.MessageBoxW(None, message, title, 0x10)
    except Exception:
        sys.stderr.write(f"{title}\n{message}\n")


def use_the_virtualenv() -> None:
    """Re-runs this file under the virtualenv's interpreter, unless already there."""
    interpreter = find_pythonw()
    if interpreter is None:
        looked = "\n".join(f"    {path}" for path in candidate_venvs())
        show_error(
            "RAG Studio",
            "No virtual environment found. Looked in:\n\n"
            f"{looked}\n\n"
            "Create one with:\n"
            "    python -m venv %LOCALAPPDATA%\\RagStudio\\venv\n"
            "    %LOCALAPPDATA%\\RagStudio\\venv\\Scripts\\python.exe -m pip install -r requirements.txt",
        )
        sys.exit(1)

    if Path(sys.executable).resolve() == interpreter.resolve():
        return
    # Not os.execv: on Windows it doesn't quote arguments, so "RAG Studio.pyw"
    # arrives split at the space and the child dies silently.
    import subprocess

    subprocess.Popen([str(interpreter), str(Path(__file__).resolve())], cwd=HERE)
    sys.exit(0)


def main() -> int:
    use_the_virtualenv()
    sys.path.insert(0, str(HERE))

    try:
        from ragstudio.__main__ import main as run
    except ImportError as error:
        show_error(
            "RAG Studio",
            f"A dependency is missing:\n\n{error}\n\n"
            "Install them with:\n"
            "    %LOCALAPPDATA%\\RagStudio\\venv\\Scripts\\python.exe -m pip install -r requirements.txt",
        )
        return 1

    try:
        return run([])
    except Exception:
        import traceback

        show_error("RAG Studio has crashed", traceback.format_exc())
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

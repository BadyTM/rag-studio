"""The desktop window: pywebview on Windows' own WebView2.

pywebview is imported inside `run`, so tests and `--browser` mode never load it.
The window remembers its size, position and whether it was maximized.
"""

from . import config
from .core.settings import MIN_WINDOW
from .db.repo import Repo

DEFAULT_SIZE = (1280, 800)
BACKGROUND = "#EEF1F5"   # --win from tokens.css, so the window does not flash white


def _on_some_screen(webview, x: int | None, y: int | None) -> bool:
    """Whether a saved position is still visible -- a monitor may have been unplugged."""
    if x is None or y is None:
        return False
    try:
        return any(s.x <= x < s.x + s.width and s.y <= y < s.y + s.height for s in webview.screens)
    except Exception:
        return False


def _own_taskbar_button() -> None:
    """Without an app id the taskbar shows pythonw.exe's icon, whatever the window carries."""
    try:
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(config.APP_ID)
    except Exception:
        pass            # cosmetic only, never worth failing to start over


def run(url: str, repo: Repo, title: str = "RAG Studio", debug: bool = False) -> None:
    """Opens the window and blocks until it is closed."""
    import webview

    _own_taskbar_button()
    saved = repo.setting("window.geometry") or {}
    normal = {
        "width": saved.get("width", DEFAULT_SIZE[0]),
        "height": saved.get("height", DEFAULT_SIZE[1]),
        "x": saved.get("x"), "y": saved.get("y"),
    }
    if not _on_some_screen(webview, normal["x"], normal["y"]):
        normal["x"] = normal["y"] = None
    state = {"maximized": saved.get("maximized", False)}

    window = webview.create_window(
        title, url,
        min_size=MIN_WINDOW,
        maximized=state["maximized"],
        background_color=BACKGROUND,
        text_select=True,
        **normal,
    )

    def on_maximized() -> None:
        state["maximized"] = True

    def on_restored() -> None:
        state["maximized"] = False

    def remember_geometry() -> None:
        # A maximized window reports the screen's size and a position just off
        # it (-7, -7 on Windows). Keep the normal geometry from before instead,
        # so un-maximizing after the next start gives back the old window.
        try:
            if not state["maximized"]:
                normal.update({
                    "width": max(int(window.width), MIN_WINDOW[0]),
                    "height": max(int(window.height), MIN_WINDOW[1]),
                    "x": int(window.x), "y": int(window.y),
                })
            repo.set_setting("window.geometry", {**normal, "maximized": state["maximized"]})
        except Exception:
            pass            # losing the window size is not worth a crash on exit

    window.events.maximized += on_maximized
    window.events.restored += on_restored
    window.events.closing += remember_geometry
    # pywebview documents `icon` as GTK/Qt only, but its WinForms backend uses it too.
    webview.start(debug=debug, icon=str(config.ICON) if config.ICON.exists() else None)

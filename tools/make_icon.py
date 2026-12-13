"""Draws the app icon: ragstudio/web/icon.ico (the window and taskbar) and icon.png (the favicon).

A blue tile in the accent colour, a page whose cited line is highlighted, and a
magnifier for retrieval. Shapes are signed distance fields on a 256-unit canvas,
supersampled and averaged down, so no imaging library is needed. Sizes under 40
px drop the magnifier and draw the highlight as a plain bar, which is all that
survives at 16 px.

    python tools/make_icon.py
"""

import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ragstudio.core.png import encode  # noqa: E402

def hexc(h, a=1.0):
    h = h.lstrip("#"); return np.array([int(h[i:i+2], 16) / 255 for i in (0, 2, 4)] + [a])

def rrect(X, Y, x0, y0, x1, y1, r):
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    hx, hy = (x1 - x0) / 2 - r, (y1 - y0) / 2 - r
    qx, qy = np.abs(X - cx) - hx, np.abs(Y - cy) - hy
    return np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - r

def circle(X, Y, cx, cy, r): return np.hypot(X - cx, Y - cy) - r

def segment(X, Y, ax, ay, bx, by, r):
    px, py, dx, dy = X - ax, Y - ay, bx - ax, by - ay
    t = np.clip((px * dx + py * dy) / (dx * dx + dy * dy), 0, 1)
    return np.hypot(px - t * dx, py - t * dy) - r

def render(size, detailed):
    ss = 8 if size <= 48 else 4
    n = size * ss
    c = (np.arange(n) + 0.5) / n * 256
    X, Y = np.meshgrid(c, c)
    img = np.zeros((n, n, 4))
    def paint(sdf, color):
        a = np.clip(0.5 - sdf * (n / 256) , 0, 1)[..., None] * color[3]
        img[..., :3] = img[..., :3] * (1 - a) + color[:3] * a
        img[..., 3:] = img[..., 3:] * (1 - a) + a
    # Tile, a slight top-to-bottom gradient of the accent.
    tile = rrect(X, Y, 12, 12, 244, 244, 52)
    grad = (Y / 256)[..., None]
    top, bottom = hexc("#3b7bf0"), hexc("#1d4ed8")
    col = top[:3] * (1 - grad) + bottom[:3] * grad
    a = np.clip(0.5 - tile * (n / 256), 0, 1)[..., None]
    img[..., :3] = col * a
    img[..., 3:] = a
    # The page, with a folded corner.
    px0, py0, px1, py1, fold = (60, 40, 184, 216, 34) if detailed else (52, 36, 204, 220, 40)
    page = rrect(X, Y, px0, py0, px1, py1, 12)
    cut = (X - (px1 - fold)) - (Y - py0)          # > 0 above the fold's diagonal
    paint(np.maximum(page, cut * 0.7071 - 0), hexc("#ffffff"))
    fold_tri = np.maximum.reduce([(px1 - fold) - X, Y - (py0 + fold), -(cut * 0.7071)])
    paint(np.maximum(fold_tri, rrect(X, Y, px0, py0, px1, py1, 12)), hexc("#c7d8fb"))
    # Lines of text, the third one highlighted.
    if detailed:
        lines = [(84, 72, 140), (84, 102, 160), (84, 132, 150), (84, 162, 120), (84, 192, 100)]
        hl = (74, 119, 170, 145); lh = 7
    else:
        lines = [(78, 84, 176), (78, 128, 166), (78, 172, 140)]
        hl = (60, 104, 196, 152); lh = 11
    paint(rrect(X, Y, *hl, 8), hexc("#facc15"))
    for i, (x0, y, x1) in enumerate(lines):
        hi = detailed and i == 2
        if not detailed and i == 1:
            continue
        paint(segment(X, Y, x0, y, x1, y, lh), hexc("#17202b" if hi else "#a9b6c8"))
    # A magnifier over the page's corner: retrieval.
    if detailed:
        cx, cy = 176, 176
        paint(circle(X, Y, cx, cy, 30), hexc("#e3ecfd"))
        paint(segment(X, Y, cx + 26, cy + 26, 222, 222, 11), hexc("#17202b"))
        paint(np.abs(circle(X, Y, cx, cy, 36)) - 9, hexc("#17202b"))
    out = img.reshape(size, ss, size, ss, 4).mean(axis=(1, 3))
    rgb = np.where(out[..., 3:] > 0, out[..., :3] / np.maximum(out[..., 3:], 1e-6), 0)
    return (np.concatenate([rgb, out[..., 3:]], axis=2) * 255 + 0.5).clip(0, 255).astype(np.uint8)

out = ROOT / "ragstudio" / "web"
sizes = [16, 20, 24, 32, 40, 48, 64, 128, 256]
pngs = {s: encode(render(s, s >= 40), level=9) for s in sizes}
(out / "icon.png").write_bytes(pngs[256])
# An .ico may hold PNGs directly (Windows Vista onwards): a header, a directory, the images.
header = struct.pack("<HHH", 0, 1, len(sizes))
offset = 6 + 16 * len(sizes); entries = b""; data = b""
for s in sizes:
    b = pngs[s]
    entries += struct.pack("<BBBBHHII", s % 256, s % 256, 0, 0, 1, 32, len(b), offset + len(data))
    data += b
(out / "icon.ico").write_bytes(header + entries + data)

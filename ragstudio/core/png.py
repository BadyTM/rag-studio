"""A minimal PNG encoder, so rendering pages does not need Pillow.

pdfium hands back raw pixels; turning them into a PNG is a header, one
zlib-compressed block and a checksum per chunk. That is all this does.
"""

import struct
import zlib

import numpy as np

_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_COLOR_TYPE = {1: 0, 3: 2, 4: 6}     # grey, RGB, RGBA


def _chunk(tag: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)


def encode(pixels: np.ndarray, level: int = 6) -> bytes:
    """Encodes an (height, width[, channels]) uint8 array as PNG."""
    if pixels.ndim == 2:
        pixels = pixels[:, :, None]
    height, width, channels = pixels.shape
    if pixels.dtype != np.uint8 or channels not in _COLOR_TYPE:
        raise ValueError(f"unsupported pixel array {pixels.dtype} x {channels}")
    # Every row starts with its filter type; 0 means "none".
    rows = np.concatenate([np.zeros((height, 1), np.uint8), pixels.reshape(height, width * channels)], axis=1)
    header = struct.pack(">IIBBBBB", width, height, 8, _COLOR_TYPE[channels], 0, 0, 0)
    return (_SIGNATURE + _chunk(b"IHDR", header)
            + _chunk(b"IDAT", zlib.compress(np.ascontiguousarray(rows).tobytes(), level))
            + _chunk(b"IEND", b""))

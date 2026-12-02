"""JPEGs turned by EXIF, including ones whose EXIF Pillow cannot write back."""

from __future__ import annotations

import io
import struct

from PIL import Image

BAD_WRITE_BACK = {
    "xmp as text": (700, 2, b"<x:xmpmeta/>\x00"),
    "resolution unit as text": (296, 2, b"inches\x00"),
    "resolution unit as 70000": (296, 4, struct.pack("<I", 70000)),
}


def marked_image(size: tuple[int, int] = (8, 4)) -> Image.Image:
    """An RGB image whose pixels all differ, so any flip or turn changes it."""
    image = Image.new("RGB", size)
    image.putdata([(16 * x, 16 * y, 7) for y in range(size[1]) for x in range(size[0])])
    return image


def jpeg_with_exif(tag: int, kind: int, value: bytes, orientation: int = 6) -> bytes:
    """A JPEG of ``marked_image`` whose EXIF holds the orientation and one tag."""
    after_ifd = 8 + 2 + 2 * 12 + 4
    inline = len(value) <= 4
    count = len(value) if kind in (1, 2, 7) else 1
    exif = b"Exif\x00\x00II*\x00" + struct.pack("<IH", 8, 2)
    exif += struct.pack("<HHIH2x", 0x0112, 3, 1, orientation)
    field = value.ljust(4, b"\x00") if inline else struct.pack("<I", after_ifd)
    exif += struct.pack("<HHI", tag, kind, count) + field
    exif += struct.pack("<I", 0) + (b"" if inline else value)
    buffer = io.BytesIO()
    marked_image().save(buffer, format="JPEG", exif=exif, quality=100)
    return buffer.getvalue()

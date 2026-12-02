"""Puts the example root on ``sys.path`` and provides small image fixtures."""

from __future__ import annotations

import io
import struct
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

QWEN = "Qwen/Qwen3-0.6B"


@pytest.fixture(scope="session")
def tokenizer() -> Any:
    """The Qwen3 tokenizer, loaded once for every renderer test."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(QWEN)


@pytest.fixture
def malformed_exif_jpeg() -> bytes:
    """A JPEG turned by EXIF whose XMP tag is stored as text, so Pillow cannot write it back."""
    text = b"<x:xmpmeta/>\x00"
    exif = b"Exif\x00\x00II*\x00" + struct.pack("<IH", 8, 2)
    exif += struct.pack("<HHIH2x", 0x0112, 3, 1, 6)
    exif += struct.pack("<HHII", 700, 2, len(text), 8 + 2 + 2 * 12 + 4)
    exif += struct.pack("<I", 0) + text
    buffer = io.BytesIO()
    Image.new("RGB", (8, 4)).save(buffer, format="JPEG", exif=exif)
    return buffer.getvalue()


@pytest.fixture
def write_image(tmp_path: Path) -> Callable[..., Path]:
    """Writes a small image under ``tmp_path`` and returns its path."""

    def write(relative: str, size: tuple[int, int] = (8, 6), mode: str = "RGB") -> Path:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        color = {"RGB": (200, 30, 10), "L": 90, "RGBA": (10, 200, 30, 128)}[mode]
        Image.new(mode, size, color).save(path, format="PNG")
        return path

    return write

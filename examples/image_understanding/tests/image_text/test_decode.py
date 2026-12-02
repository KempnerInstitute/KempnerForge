"""Tests for image decoding."""

from __future__ import annotations

import io
import struct
from collections.abc import Callable
from pathlib import Path

import pytest
from exif_images import jpeg_with_exif, marked_image
from image_text.decode import UnreadableImageError, decode_rgb, decode_upright
from PIL import Image, ImageOps

EXIF_ORIENTATION = 0x0112


class TestDecodeRgb:
    def test_decodes_a_file(self, write_image: Callable) -> None:
        image = decode_rgb(write_image("a.png", size=(4, 3), mode="L"))
        assert image.mode == "RGB" and image.size == (4, 3)

    def test_decodes_bytes(self) -> None:
        buffer = io.BytesIO()
        Image.new("RGBA", (2, 5)).save(buffer, format="PNG")
        assert decode_rgb(buffer.getvalue()).size == (2, 5)

    def test_a_saved_error_page_is_unreadable(self, tmp_path: Path) -> None:
        stub = tmp_path / "stub"
        stub.write_text("404 Client Error: Not Found for url")
        with pytest.raises(UnreadableImageError, match="stub"):
            decode_rgb(stub)

    def test_garbage_bytes_are_unreadable(self) -> None:
        with pytest.raises(UnreadableImageError, match="4 bytes"):
            decode_rgb(b"\x00\x01\x02\x03")

    def test_truncated_data_is_unreadable(self) -> None:
        buffer = io.BytesIO()
        Image.new("RGB", (64, 64), (1, 2, 3)).save(buffer, format="PNG")
        with pytest.raises(UnreadableImageError):
            decode_rgb(buffer.getvalue()[: len(buffer.getvalue()) // 2])

    def test_a_missing_file_raises_its_own_error(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            decode_rgb(tmp_path / "absent.png")

    def test_other_errors_propagate(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def out_of_memory(*args, **kwargs):
            raise MemoryError

        monkeypatch.setattr(Image, "open", out_of_memory)
        with pytest.raises(MemoryError):
            decode_rgb(b"\x00")

    @pytest.mark.parametrize("image_format", ["JPEG", "PNG", "TIFF"])
    @pytest.mark.parametrize("orientation", range(1, 9))
    def test_turns_like_exif_transpose(self, orientation: int, image_format: str) -> None:
        if image_format == "JPEG":
            data = jpeg_with_exif(0x0128, 3, struct.pack("<H", 2), orientation)
        else:
            exif = Image.Exif()
            exif[EXIF_ORIENTATION] = orientation
            buffer = io.BytesIO()
            marked_image().save(buffer, format=image_format, exif=exif)
            data = buffer.getvalue()
        with Image.open(io.BytesIO(data)) as image:
            expected = ImageOps.exif_transpose(image).convert("RGB")
        decoded = decode_upright(data)
        assert decoded.orientation == orientation
        assert decoded.image.size == expected.size
        assert decoded.image.tobytes() == expected.tobytes()

    def test_an_exif_pillow_cannot_write_back_keeps_the_upright_image(
        self, bad_write_back_jpeg: bytes
    ) -> None:
        with (
            Image.open(io.BytesIO(bad_write_back_jpeg)) as image,
            pytest.raises((TypeError, struct.error)),
        ):
            ImageOps.exif_transpose(image)
        with Image.open(io.BytesIO(bad_write_back_jpeg)) as image:
            expected = image.convert("RGB").transpose(Image.Transpose.ROTATE_270)
        decoded = decode_upright(bad_write_back_jpeg)
        assert (decoded.orientation, decoded.stored_size, decoded.image.size) == (6, (8, 4), (4, 8))
        assert decoded.image.tobytes() == expected.tobytes()

    def test_exif_orientation_turns_the_image_upright(self, tmp_path: Path) -> None:
        exif = Image.Exif()
        exif[EXIF_ORIENTATION] = 6
        path = tmp_path / "rotated.jpg"
        Image.new("RGB", (8, 4)).save(path, exif=exif)
        assert decode_rgb(path).size == (4, 8)

    @pytest.mark.parametrize("image_format", ["PNG", "TIFF"])
    @pytest.mark.parametrize("orientation", range(1, 9))
    def test_stored_pixels_follow_the_orientation(
        self, tmp_path: Path, orientation: int, image_format: str
    ) -> None:
        """A point on the stored grid lands on the same pixel of the upright image."""
        image = Image.new("RGB", (8, 4))
        image.putpixel((6, 1), (255, 255, 255))
        exif = Image.Exif()
        exif[EXIF_ORIENTATION] = orientation
        path = tmp_path / "marked.png"
        image.save(path, format=image_format, exif=exif)
        decoded = decode_upright(path)
        assert (decoded.orientation, decoded.stored_size) == (orientation, (8, 4))
        ((px, py),) = decoded.percent([(6.5, 1.5)])
        width, height = decoded.image.size
        assert decoded.image.getpixel((int(px / 100 * width), int(py / 100 * height))) == (
            255,
            255,
            255,
        )

"""FineVision subsets read from their memory-mappable Arrow copy.

``scripts/convert_finevision_to_arrow.py`` writes each parquet file of a subset as
an Arrow IPC file with one record batch per row group, plus ``index.npz``: the
file list, record batches per file, rows per batch, whether each row ends with a
reply, per-row image counts and the rating columns. Rows are numbered across the subset in that
file and batch order.
"""

from __future__ import annotations

import bisect
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
from PIL import Image
from torch.utils.data import Dataset

from .decode import decode_rgb
from .document import Document, Turn
from .skip import MAX_ATTEMPTS, SkipLog, UnusableRowError, check_max_attempts, first_usable

RATING_COLUMNS = (
    "relevance_min",
    "visual_dependency_min",
    "image_correspondence_min",
    "formatting_min",
)


def _turn(turn: dict[str, Any] | None) -> Turn:
    if turn is None:
        raise UnusableRowError("a turn is null")
    return Turn(turn.get("user") or "", (turn.get("assistant") or "",))


def _holds_image(item: Any) -> bool:
    """Whether an images entry holds image bytes; a blank or null entry holds none."""
    return isinstance(item, dict) and item.get("bytes") is not None


def _decode(item: dict[str, Any] | None) -> Image.Image:
    if item is None or item.get("bytes") is None:
        raise UnusableRowError("an image holds no bytes")
    return decode_rgb(item["bytes"])


class FineVisionArrow(Dataset):
    """The kept conversations of one FineVision subset.

    Rows pass when their conversation holds a turn and its last turn has a reply,
    every ``min_ratings`` column meets its threshold (a missing rating, stored as
    ``-1``, fails), and the row has between ``min_images`` and ``max_images``
    images. The defaults keep every row: the rows without images as text-only
    documents, and every image of the others. ``min_images=1`` leaves the text-only
    rows out, and a ``text_only`` reader keeps only them, never reading the image
    column. An images entry without image bytes, blank or null, is not an image:
    the converter does not count it and the reader leaves it out, so a row whose
    only entries are blank reads as a text-only document. ``num_images`` overrides
    the per-row image counts stored in ``index.npz``; they are needed only to
    filter by image count. Every turn is kept, a missing user message or reply read
    as empty text; a row with a null turn, whose image does not decode, or that an
    index counted before blank entries stopped counting and that holds fewer than
    ``min_images`` images after all, is passed over for the next row, up to
    ``max_attempts`` in a row, and ``skipped`` counts them. At most
    ``max_open_files`` Arrow files stay mapped per process. ``max_images`` holds
    the most images a kept row can bring (``None`` for any number).
    """

    def __init__(
        self,
        subset_dir: str | Path,
        *,
        max_images: int | None = None,
        min_images: int = 0,
        num_images: np.ndarray | None = None,
        min_ratings: dict[str, int] | None = None,
        text_only: bool = False,
        max_attempts: int = MAX_ATTEMPTS,
        max_open_files: int = 256,
    ) -> None:
        if max_open_files < 1:
            raise ValueError(f"max_open_files must be positive, got {max_open_files}")
        if max_images is not None and max_images < 1:
            raise ValueError(f"max_images must be positive or None, got {max_images}")
        if min_images < 0:
            raise ValueError(f"min_images must not be negative, got {min_images}")
        if max_images is not None and min_images > max_images:
            raise ValueError(f"min_images={min_images} exceeds max_images={max_images}")
        if text_only and min_images:
            raise ValueError("text_only keeps the rows without images; min_images must be 0")
        self.subset_dir = Path(subset_dir)
        self.text_only = text_only
        self.min_images = min_images
        self.max_images = 0 if text_only else max_images
        self.max_attempts = check_max_attempts(max_attempts)
        self.max_open_files = max_open_files
        self._skips = SkipLog()
        with np.load(self.subset_dir / "index.npz") as loaded:
            index = dict(loaded)
        self.files = [str(name) for name in index["files"]]
        batch_rows = index["batch_rows"]
        self._batch_starts = np.concatenate([[0], np.cumsum(batch_rows)[:-1]]).tolist()
        self._batches = [
            (file, batch)
            for file, count in enumerate(index["file_batches"].tolist())
            for batch in range(count)
        ]
        keep = index["keep"].astype(bool).copy()
        for name, threshold in (min_ratings or {}).items():
            if name not in RATING_COLUMNS:
                raise ValueError(f"unknown rating {name!r}; expected one of {RATING_COLUMNS}")
            if name not in index:
                raise ValueError(f"{self.subset_dir / 'index.npz'} has no {name}; rebuild it")
            keep &= index[name] >= threshold
        counts = num_images if num_images is not None else index.get("num_images")
        if text_only or min_images or max_images is not None:
            if counts is None:
                raise ValueError(
                    f"{self.subset_dir / 'index.npz'} has no num_images; pass num_images "
                    "or rebuild the index with scripts/convert_finevision_to_arrow.py"
                )
            if len(counts) != len(keep):
                raise ValueError(f"num_images has {len(counts)} rows, the index {len(keep)}")
            if text_only:
                keep &= counts == 0
            else:
                keep &= counts >= min_images
                if max_images is not None:
                    keep &= counts <= max_images
        self.rows = np.flatnonzero(keep).astype(np.int64)
        if not len(self.rows):
            raise ValueError(f"no row of {self.subset_dir} passes the filters")
        self._readers: OrderedDict[int, Any] = OrderedDict()

    @property
    def skipped(self) -> int:
        return self._skips.count

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_readers"] = OrderedDict()
        return state

    def __len__(self) -> int:
        return len(self.rows)

    def _reader(self, file: int) -> Any:
        reader = self._readers.pop(file, None)
        if reader is None:
            if len(self._readers) >= self.max_open_files:
                self._readers.popitem(last=False)
            path = self.subset_dir / self.files[file]
            reader = pa.ipc.open_file(pa.memory_map(str(path), "r"))
        self._readers[file] = reader
        return reader

    def row(self, index: int) -> dict[str, Any]:
        """The ``images`` (unless text-only), ``texts`` and ``source`` of kept row ``index``."""
        global_row = int(self.rows[index])
        position = bisect.bisect_right(self._batch_starts, global_row) - 1
        file, batch = self._batches[position]
        offset = global_row - self._batch_starts[position]
        record = self._reader(file).get_batch(batch).slice(offset, 1)
        columns = ["texts", "source"] if self.text_only else ["images", "texts", "source"]
        present = [name for name in columns if name in record.schema.names]
        return {name: record.column(name)[0].as_py() for name in present}

    def _read(self, index: int) -> Document:
        row = self.row(index)
        turns = tuple(map(_turn, row["texts"] or []))
        if not turns:
            raise UnusableRowError("the conversation holds no turn")
        images = ()
        if not self.text_only:
            images = tuple(_decode(item) for item in row.get("images") or [] if _holds_image(item))
            if len(images) < self.min_images:
                raise UnusableRowError(
                    f"fewer than min_images={self.min_images} entries hold image bytes"
                )
        return Document(images=images, turns=turns, kind="conversation")

    def read_with_index(self, index: int) -> tuple[int, Document]:
        """The actual row index and document after passing over unusable rows."""
        if not 0 <= index < len(self):
            raise IndexError(f"index {index} is out of range for {len(self)} rows")
        return first_usable(
            index, len(self), self.max_attempts, lambda row: (row, self._read(row)), self._skips
        )

    def __getitem__(self, index: int) -> Document:
        return self.read_with_index(index)[1]

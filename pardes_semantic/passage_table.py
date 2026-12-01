"""A model's passage table: a vector for each piece of its tokenizer's vocabulary, so that a passage's vector is the
sum of its pieces' (the public "static embeddings" method, Model2Vec's). It stands in for the model where the app
highlights the passage of a found line closest in meaning to the query: no run of the model, some microseconds a
passage. highlight_table.py learns it from the model itself; `PassageTable.kt` in the app reads the same file, and
the functions here are its reference (highlight_table.py fixtures writes what a parity test compares).

The file, little-endian (`passage-table.bin`, named in the model's pardes-model.json under `passageTable`):

    0    4   "PPT1"
    4    4   int32    dimension: the model's
    8    4   int32    rows: the pieces that have a vector
    12   4   int32    vocabulary: the tokenizer's vocabulary size
    16   4   float32  scale: a row's values times it are the learnt vector's (the cosine needs none)
    20   4   int32    the length of the model's id, in bytes
    24   n   the model's id (UTF-8), then zeros up to a multiple of 4
    ..   4 * vocabulary   int32  the row of each piece, by its id; -1 for a piece without a vector
    ..   rows * dimension int8   the rows, the pieces most frequent in the library first

One scale for the whole table: a passage's vector is a sum of rows, so what a row loses to rounding matters by its
size in the sum, not by its own length, and the sum is then one of integers, the same in Python and in Kotlin. Rows of
unit length each (the vector index's quantization) lose 4% of the agreement with the model: a row's length is how much
its piece weighs in the passage. The rows come most frequent first, so that the app, which maps the file, touches few
of its pages.
"""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # numpy is taken where it is used: package_pack.py reads a table's header without it
    import numpy as np

MAGIC = b"PPT1"
FILE_NAME = "passage-table.bin"
_HEADER = struct.Struct("<4siiifi")


def model_of(path: Path) -> str:
    """The id of the model the table in [path] was learnt from, read from its header alone (package_pack.py checks a
    pack's table with it, where numpy is not installed)."""
    with path.open("rb") as f:
        magic, _, _, _, _, name_bytes = _HEADER.unpack(f.read(_HEADER.size))
        if magic != MAGIC:
            raise ValueError(f"{path} is not a passage table")
        return f.read(name_bytes).decode("utf-8")


@dataclass
class PassageTable:
    model: str                 # the id of the model it was learnt from (pardes-model.json's)
    scale: float
    row_of: np.ndarray         # int32 [vocabulary]: a piece's row, -1 without one
    rows: np.ndarray           # int8 [rows, dimension]

    @property
    def dimension(self) -> int:
        return self.rows.shape[1]

    def sums(self, pieces: list[list[int]]) -> np.ndarray:
        """Each passage's vector, the sum of its pieces' rows (int64 [passages, dimension]); zeros when none has one."""
        import numpy as np
        out = np.zeros((len(pieces), self.dimension), np.int64)
        for k, ids in enumerate(pieces):
            rows = self.row_of[np.asarray(ids, np.int64)] if len(ids) else np.zeros(0, np.int32)
            rows = rows[rows >= 0]
            if len(rows):
                out[k] = self.rows[rows].sum(axis=0, dtype=np.int64)
        return out

    def scores(self, query: np.ndarray, pieces: list[list[int]]) -> np.ndarray:
        """The cosine of each passage's vector with [query] (the model's vector of a query, normalized), as the app
        computes it; 0 for a passage none of whose pieces has a vector."""
        import numpy as np
        sums = self.sums(pieces).astype(np.float64)
        norms = np.sqrt((sums * sums).sum(axis=1))
        dots = sums @ np.asarray(query, np.float64)
        return np.where(norms > 0, dots / np.maximum(norms, 1e-300), 0.0).astype(np.float32)


def quantize(table: np.ndarray, counts: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, float]:
    """A learnt table (float [vocabulary, dimension], zeros for a piece without a vector) as the file holds it: the
    row of each piece, the rows as int8 under one scale, and the scale. [counts] (how often each piece comes in the
    library) orders the rows, the most frequent first; without it, by the pieces' ids."""
    import numpy as np
    table = np.asarray(table, np.float32)
    has = np.abs(table).max(axis=1) > 0
    scale = float(np.abs(table).max()) / 127.0
    if scale == 0.0:
        raise ValueError("an empty table")
    ids = np.flatnonzero(has)
    if counts is not None:
        ids = ids[np.argsort(-np.asarray(counts, np.int64)[ids], kind="stable")]
    rows = np.clip(np.rint(table[ids] / scale), -127, 127).astype(np.int8)
    # A piece whose vector rounds to nothing has no row: it would add nothing to a sum
    kept = np.abs(rows).max(axis=1) > 0
    ids, rows = ids[kept], rows[kept]
    row_of = np.full(table.shape[0], -1, np.int32)
    row_of[ids] = np.arange(len(ids), dtype=np.int32)
    return row_of, rows, scale


def write(path: Path, model: str, row_of: np.ndarray, rows: np.ndarray, scale: float) -> str:
    """Writes the table, and returns the file's sha256."""
    import numpy as np
    name = model.encode("utf-8")
    padded = name + b"\0" * (-len(name) % 4)
    data = (_HEADER.pack(MAGIC, rows.shape[1], rows.shape[0], len(row_of), scale, len(name)) + padded
            + np.asarray(row_of, "<i4").tobytes() + np.ascontiguousarray(rows, np.int8).tobytes())
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def read(path: Path) -> PassageTable:
    import numpy as np
    data = path.read_bytes()
    magic, dimension, rows, vocabulary, scale, name_bytes = _HEADER.unpack_from(data)
    if magic != MAGIC:
        raise ValueError(f"{path} is not a passage table")
    at = _HEADER.size
    model = data[at:at + name_bytes].decode("utf-8")
    at += name_bytes + (-name_bytes % 4)
    if len(data) != at + 4 * vocabulary + rows * dimension:
        raise ValueError(f"{path}: {len(data)} bytes for {rows} rows of {dimension} and a vocabulary of {vocabulary}")
    row_of = np.frombuffer(data, "<i4", vocabulary, at)
    at += 4 * vocabulary
    return PassageTable(model, scale, row_of, np.frombuffer(data, np.int8, rows * dimension, at).reshape(rows, dimension))


def candidates(scores: np.ndarray, gap: float, top: int) -> list[int]:
    """Of a line's passages (their [scores] by the table), those the model reads to pick one: the passages within
    [gap] of the table's first, [top] of them at most, the table's first first. One alone is the table's own pick,
    with no run of the model. The app's rule (PassagePicks.kt)."""
    order = sorted(range(len(scores)), key=lambda i: (-float(scores[i]), i))
    return [i for i in order[:top] if float(scores[order[0]]) - float(scores[i]) < gap] or order[:1]

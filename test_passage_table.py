"""pardes_semantic/passage_table.py: the file as it is written and read back, a passage weighed by the sum of its
pieces' rows, and the rule that says which passages the model reads. The rule's cases are those of the app's
PassagePicksTest.kt, and the weighing's those of PassageTableTest.kt: the two have to stay the same.

    python test_passage_table.py      (or pytest)
"""

import hashlib
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pardes_semantic import passage_table as t  # noqa: E402

MODEL = "tuned@test/pardes-clean-1"


def table(rows: dict[int, list[int]], vocabulary: int = 8) -> t.PassageTable:
    row_of = np.full(vocabulary, -1, np.int32)
    for row, piece in enumerate(rows):
        row_of[piece] = row
    return t.PassageTable(MODEL, 1.0, row_of, np.array(list(rows.values()), np.int8))


def test_a_passage_is_weighed_by_the_sum_of_its_pieces_rows():
    scores = table({2: [100, 0, 0], 5: [0, 100, 0]}).scores(np.array([1, 0, 0], np.float32), [[2], [5], [2, 5], [2, 2, 5]])
    assert np.allclose(scores, [1, 0, 1 / np.sqrt(2), 2 / np.sqrt(5)], atol=1e-6)


def test_a_piece_without_a_row_adds_nothing_and_a_passage_of_none_is_close_to_nothing():
    rows = {2: [100, 0, 0], 5: [0, 100, 0], 7: [-100, 0, 0]}
    scores = table(rows).scores(np.array([0.6, 0.8, 0], np.float32), [[2, 3], [3], [], [2, 7]])
    assert np.allclose(scores, [0.6, 0, 0, 0], atol=1e-6)


def test_the_file_is_read_back_as_written_and_names_its_model():
    rng = np.random.default_rng(1)
    learnt = np.zeros((50, 16), np.float32)
    learnt[[3, 9, 20, 41]] = rng.standard_normal((4, 16)) * [[1], [0.2], [3], [0.5]]
    counts = np.zeros(50, np.int64)
    counts[[3, 9, 20, 41]] = [5, 900, 40, 7]
    row_of, rows, scale = t.quantize(learnt, counts)
    # The most frequent piece first
    assert [int(row_of[i]) for i in (9, 20, 41, 3)] == [0, 1, 2, 3] and (row_of >= 0).sum() == 4
    assert np.abs(rows).max() == 127 and abs(scale * 127 - np.abs(learnt).max()) < 1e-6
    # What a row loses to the rounding is under half a step of the one scale
    assert np.abs(rows[row_of[[3, 9, 20, 41]]] * scale - learnt[[3, 9, 20, 41]]).max() <= scale / 2 + 1e-7
    for model in ("m", "mo", "mod", MODEL):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / t.FILE_NAME
            digest = t.write(path, model, row_of, rows, scale)
            assert digest == hashlib.sha256(path.read_bytes()).hexdigest()
            assert t.model_of(path) == model
            back = t.read(path)
            assert back.model == model and abs(back.scale - scale) < 1e-9
            assert np.array_equal(back.row_of, row_of) and np.array_equal(back.rows, rows)


def test_a_piece_whose_vector_rounds_to_nothing_has_no_row():
    learnt = np.zeros((6, 4), np.float32)
    learnt[1] = [10, 0, 0, 0]
    learnt[4] = [0.01, 0, 0, 0]
    row_of, rows, _ = t.quantize(learnt)
    assert row_of.tolist() == [-1, 0, -1, -1, -1, -1] and rows.tolist() == [[127, 0, 0, 0]]


def test_a_file_that_is_no_whole_table_is_refused():
    row_of, rows, scale = t.quantize(np.eye(4, dtype=np.float32))
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / t.FILE_NAME
        t.write(path, MODEL, row_of, rows, scale)
        whole = path.read_bytes()
        for damaged in (whole[:-1], whole + b"\0", b"JUNK" + whole[4:]):
            path.write_bytes(damaged)
            try:
                t.read(path)
            except ValueError:
                continue
            raise AssertionError("a damaged table was read")


def test_the_rule():
    """PassagePicksTest.kt's cases."""
    f = lambda *scores: np.array(scores, np.float32)  # noqa: E731
    # A passage that stands alone is the pick; at the gap exactly, the second is no longer close
    assert t.candidates(f(0.30, 0.55, 0.20), 0.12, 5) == [1]
    assert t.candidates(f(0.5, 0.25), 0.25, 5) == [0]
    # The passages within the gap of the closest, the closest first
    scores = f(0.50, 0.20, 0.58, 0.47, 0.45)
    assert t.candidates(scores, 0.12, 5) == [2, 0, 3]
    assert t.candidates(scores, 0.14, 5) == [2, 0, 3, 4]
    assert t.candidates(scores, 1.0, 5) == [2, 0, 3, 4, 1]
    # No more than the top, and never fewer than one
    scores = f(0.50, 0.51, 0.52, 0.53)
    assert t.candidates(scores, 0.12, 2) == [3, 2]
    assert t.candidates(scores, 0.0, 5) == [3]
    assert t.candidates(scores, 0.12, 0) == [3]
    assert t.candidates(f(), 0.12, 5) == []
    # Passages as close as each other stay in the line's order
    assert t.candidates(f(0, 0, 0), 0.12, 5) == [0, 1, 2]
    assert t.candidates(f(0.4, 0.5, 0.1, 0.5), 0.12, 5) == [1, 3, 0]


if __name__ == "__main__":
    for name, test in sorted(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)

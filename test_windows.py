"""pardes_semantic/windows.py: where the windows of a line longer than the model reads start.

    python test_windows.py      (or pytest)
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pardes_semantic.windows import later_windows, window_starts  # noqa: E402


def words(*lengths: int) -> list[int]:
    """Each token's word, for words of [lengths] tokens."""
    return [k for k, n in enumerate(lengths) for _ in range(n)]


def test_a_line_the_model_reads_whole_has_no_window():
    assert window_starts(words(*[1] * 10), room=10, stride=6) == []
    assert window_starts([], room=10, stride=6) == []


def test_a_window_every_stride_and_a_last_one_that_ends_with_the_line():
    # 25 tokens, each a word: after the first ten, a window at 6 and at 12, and the last ten
    assert window_starts(words(*[1] * 25), room=10, stride=6) == [6, 12, 15]
    # One token more than the model reads: the last ten alone
    assert window_starts(words(*[1] * 11), room=10, stride=6) == [1]


def test_a_window_starts_with_a_word():
    # Words of three tokens: the window at 6 starts a word, the one at 12 too; the last, due at 14, moves on to 15
    assert window_starts(words(*[3] * 8), room=10, stride=6) == [6, 12, 15]
    # Words of four: the window due at 6 moves back to 4, the last, due at 10, moves on to 12
    assert window_starts(words(*[4] * 5), room=10, stride=6) == [4, 12]


def test_a_word_longer_than_the_reach_is_cut():
    # One word of 30 tokens: no word starts within the reach, and the windows stay where they are due
    assert window_starts(words(30), room=10, stride=6) == [6, 12, 18, 20]


def test_no_token_is_left_out_and_no_window_is_longer_than_the_model_reads():
    rng = random.Random(7)
    for _ in range(2000):
        room = rng.randint(4, 60)
        stride = rng.randint(1, room)
        word_ids = words(*[rng.choice((1, 1, 1, 2, 3, 5, 9, 40)) for _ in range(rng.randint(1, 80))])
        starts = window_starts(word_ids, room, stride)
        if len(word_ids) <= room:
            assert starts == []
            continue
        assert starts == sorted(set(starts)) and starts[0] > 0, (room, stride, starts)
        end = room   # the first window's
        for s in starts:
            assert s <= end, (room, stride, word_ids, starts)
            end = min(s + room, len(word_ids))
        assert end == len(word_ids) and starts[-1] >= len(word_ids) - room


def test_the_windows_as_ranges_of_the_text():
    text = "אב גד הו זח טי כל מנ סע פצ קר שת"
    spans = [(i, i + 2) for i in range(0, len(text), 3)]   # a token for each word
    assert later_windows(spans, list(range(len(spans))), room=4, stride=3) == [(9, 20), (18, 29), (21, 32)]
    assert [text[a:b] for a, b in later_windows(spans, list(range(len(spans))), room=8, stride=6)] == ["זח טי כל מנ סע פצ קר שת"]


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
    print("ok")

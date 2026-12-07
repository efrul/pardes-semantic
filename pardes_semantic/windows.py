"""The windows of a line longer than the model reads (eval-pool/results-long-lines.md).

The model reads a line's first 512 tokens. A quarter of the library's text is in lines longer than that, and half of
that text is past the cut: nothing of it is in the line's vector. With embed_corpus.py --windows such a line also gets a
vector for each window of the model's length after its first, under its own line id, and the app's search keeps the
closest of a line's vectors.
"""


def window_starts(word_ids: list[int], room: int, stride: int) -> list[int]:
    """Where the windows of a line of more than [room] tokens start after its first, as indexes of its tokens: one
    every [stride] tokens, and a last one that ends with the line. [word_ids] is each token's word.

    A start moves to the first token of a word, back for the ones in the line's middle and on for the last: a window's
    text alone then gives the line's own tokens there, and never more than [room]. It moves half the windows' overlap
    at most, so that no token is left out; past that (a word of tens of tokens) the window starts inside the word."""
    n = len(word_ids)
    if n <= room:
        return []
    reach = min((room - stride) // 2, stride - 1)

    def word_start(at: int, step: int) -> int:
        for t in range(at, at + step * (reach + 1), step):
            if word_ids[t] != word_ids[t - 1]:
                return t
        return at

    return [word_start(s, -1) for s in range(stride, n - room, stride)] + [word_start(n - room, 1)]


def later_windows(spans: list[tuple[int, int]], word_ids: list[int], room: int, stride: int) -> list[tuple[int, int]]:
    """The windows of a text after its first ([window_starts]) as ranges of its characters: [spans] is where each of
    its tokens is in it."""
    return [(spans[s][0], spans[min(s + room, len(spans)) - 1][1]) for s in window_starts(word_ids, room, stride)]

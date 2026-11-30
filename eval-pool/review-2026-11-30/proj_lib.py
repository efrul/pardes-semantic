"""Review: helpers for the projection experiments. Both models' full-precision library vectors, matched by line id."""
import json
from pathlib import Path
import numpy as np

A, B = Path('build/kaggle-output/embed/vectors'), Path('build/kaggle-output/embedb/vectors')


def open_vectors(folder):
    count, dim = (int(x) for x in (folder / 'meta.txt').read_text().split())
    ids = np.fromfile(folder / 'ids.i64', dtype='<i8')
    return ids, np.memmap(folder / 'vecs.f32', dtype='<f4', mode='r', shape=(count, dim))


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


class Library:
    def __init__(self):
        self.ids_a, self.va = open_vectors(A)
        self.ids_b, self.vb = open_vectors(B)
        self.order_a, self.order_b = np.argsort(self.ids_a, kind='stable'), np.argsort(self.ids_b, kind='stable')
        self.ids = self.ids_a[self.order_a]
        assert np.array_equal(self.ids, self.ids_b[self.order_b])

    def rows(self, vecs, rows):
        o = np.argsort(rows, kind='stable')
        out = np.empty((len(rows), vecs.shape[1]), dtype=np.float32)
        out[o] = vecs[rows[o]].astype(np.float32)
        return out

    def joined_at(self, pos, wa=0.5):
        """Sorted-id positions -> the joined vectors (each part normalized, times sqrt of its weight)."""
        a = unit(self.rows(self.va, self.order_a[pos])) * np.float32(np.sqrt(wa))
        b = unit(self.rows(self.vb, self.order_b[pos])) * np.float32(np.sqrt(1 - wa))
        return np.hstack([a, b])

    def lines(self, line_ids, wa=0.5):
        """Line ids -> (found mask, joined vectors of the found ones)."""
        line_ids = np.asarray(line_ids, dtype=np.int64)
        pos = np.minimum(np.searchsorted(self.ids, line_ids), len(self.ids) - 1)
        found = self.ids[pos] == line_ids
        return found, self.joined_at(pos[found], wa)


def pca(sample64, dim, centre=True):
    """Top [dim] eigenvectors (rows) of the sample's covariance (centre) or second moment (not), and all eigenvalues."""
    x = sample64 - sample64.mean(axis=0) if centre else sample64
    values, vectors = np.linalg.eigh(x.T @ x / len(x))
    return vectors[:, ::-1][:, :dim].T.astype(np.float32), values[::-1]

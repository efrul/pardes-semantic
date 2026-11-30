"""Review: how much a small error in BEREL's query vector costs (the app's ONNX Runtime gives another vector than
Python's: cosine 0.995 on average, 0.987 at the least, as results-joint.md reports). BEREL's half of each query is
turned by a random direction to a given cosine, the documents as shipped."""
import math, sys
import numpy as np
sys.path[:0] = [str(__import__('pathlib').Path(__file__).resolve().parent), '.']
from proj_lib import Library, unit
from proj_tests import load_tests
lib = Library()
P = np.fromfile('build/kaggle-output/joint5/vectors-joint/projection.f32', dtype='<f4').reshape(384, 1152)
tests = load_tests(lib, which={'judge2', 'collection', 'micropedia'})
ship = lambda X: unit(X @ P.T)
base = {}
for t in tests:
    t.Dp = ship(t.D); base[t.name] = None
def run(t, Q):
    D0, Q0 = t.D, t.Q; t.D, t.Q = t.Dp, ship(Q); r = t.result(lambda X: X)['first']; t.D, t.Q = D0, Q0; return r
for t in tests: base[t.name] = run(t, t.Q)
print('as measured (Python\'s vectors):', {t.name: int(base[t.name].sum()) for t in tests})
for cos in (0.995, 0.987, 0.97):
    out = {t.name: [] for t in tests}; flips = {t.name: [] for t in tests}
    for seed in range(5):
        rng = np.random.default_rng(seed)
        for t in tests:
            Q = t.Q.copy(); b = Q[:, 384:]; nb = np.linalg.norm(b, axis=1, keepdims=True); u = b / np.maximum(nb, 1e-12)
            n = rng.standard_normal(b.shape).astype(np.float32); n -= (n * u).sum(1, keepdims=True) * u; n = unit(n)
            Q[:, 384:] = (cos * u + math.sqrt(1 - cos * cos) * n) * nb
            r = run(t, Q); out[t.name].append(int(r.sum())); flips[t.name].append(int((r != base[t.name]).sum()))
    print(f'BEREL\'s query vector at cosine {cos}:', {k: f'{np.mean(v):.1f} (changed {np.mean(flips[k]):.0f})' for k, v in out.items()})

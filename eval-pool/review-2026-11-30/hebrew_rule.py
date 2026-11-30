"""Review: what a search gets from the joint index when BEREL's half is left out of the query (the rule for a query
without a Hebrew letter), measured on Hebrew searches as a stand-in: the half zeroed (as shipped), or filled with a
linear guess of BEREL's vector from tune14's (fitted on library lines). Against tune14's own index (pack 5)."""
import json, math, sys, os
import numpy as np
sys.path[:0] = [str(__import__('pathlib').Path(__file__).resolve().parent), '.']
from proj_lib import Library, unit
from proj_tests import load_tests

lib = Library()
P = np.fromfile('build/kaggle-output/joint5/vectors-joint/projection.f32', dtype='<f4').reshape(384, 1152)
pos = np.sort(np.random.default_rng(5).choice(len(lib.ids), size=100_000, replace=False))
X = lib.joined_at(pos)
A, B = unit(X[:, :384]).astype(np.float64), unit(X[:, 384:]).astype(np.float64)
W = np.linalg.solve(A.T @ A + 1e-3 * len(A) * np.eye(384) / 384, A.T @ B)         # ridge: a -> b
pred = unit((A[:5000] @ W).astype(np.float32)); print('linear guess of BEREL\'s vector of a line from tune14\'s: mean cosine', round(float((pred * unit(B[:5000].astype(np.float32))).sum(1).mean()), 3))
W32 = W.astype(np.float32)
tests = load_tests(lib, which={'judge2', 'collection', 'micropedia'})
ship = lambda X: unit(X @ P.T)
def with_q(t, qf):
    """The test with its queries changed by qf (documents as shipped)."""
    D0, Q0 = t.D, t.Q
    t.D, t.Q = ship(D0), qf(Q0)
    r = t.result(lambda X: X); t.D, t.Q = D0, Q0
    return r
def zeroed(Q):
    Z = Q.copy(); Z[:, 384:] = 0; return ship(Z)
def guessed(Q):
    Z = Q.copy(); a = unit(Z[:, :384]); Z[:, 384:] = unit(a @ W32) * np.float32(math.sqrt(0.5)); Z[:, :384] = a * np.float32(math.sqrt(0.5)); return ship(Z)
rows = {'both halves (a Hebrew search, as shipped)': lambda Q: ship(Q), 'BEREL\'s half zeroed (the rule)': zeroed, 'BEREL\'s half guessed from tune14\'s': guessed}
res = {name: {t.name: with_q(t, qf) for t in tests} for name, qf in rows.items()}
res['tune14 on its own index (pack 5, float)'] = {t.name: t.result(lambda X: unit(X[:, :384])) for t in tests}
base = 'tune14 on its own index (pack 5, float)'
for name, r in res.items():
    cells = []
    for t in tests:
        a, b = res[base][t.name]['first'], r[t.name]['first']
        oa, ob = int((a & ~b).sum()), int((b & ~a).sum())
        cells.append(f"{t.name}: {int(b.sum())} ({oa}:{ob}{'*' if abs(oa - ob) > 2 * math.sqrt(oa + ob) and oa + ob else ''})")
    print(name, '|', ' | '.join(cells))
print('(first; in brackets against tune14 on its own index: only tune14 : only this, * above the noise)')

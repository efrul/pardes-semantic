"""Review: is the shipped projection (centred-PCA directions applied without centring) the right one? Variants of the
projection of the joined vectors, each measured on the same tests. Prints counts only."""
import json, math, sys, time, sqlite3
import numpy as np
sys.path[:0] = [str(__import__('pathlib').Path(__file__).resolve().parent), '.']
from proj_lib import Library, unit, pca
from proj_tests import load_tests
from pardes_semantic.model import quantize_int8

t0 = time.time()
lib = Library()
N = len(lib.ids)
P_ship = np.fromfile('build/kaggle-output/joint5/vectors-joint/projection.f32', dtype='<f4').reshape(384, 1152)


def moments(pos, chunk=50_000):
    n, s, S = 0, np.zeros(1152), np.zeros((1152, 1152))
    for i in range(0, len(pos), chunk):
        x = lib.joined_at(pos[i:i + chunk]).astype(np.float64)
        s += x.sum(0); S += x.T @ x; n += len(x)
    return s / n, S / n


def eig(M):
    values, vectors = np.linalg.eigh(M)
    return values[::-1], vectors[:, ::-1].T.astype(np.float32)


fit = np.sort(np.random.default_rng(5811).choice(N, size=200_000, replace=False))
mu, S = moments(fit)
cov = S - np.outer(mu, mu)
val_c, vec_c = eig(cov)
val_u, vec_u = eig(S)
P_mine = vec_c[:384]
print(f'[{time.time() - t0:.0f}s] fit of 200,000 lines (seed 5811) redone')
print('centred PCA keeps', f'{val_c[:384].sum() / val_c.sum():.4f}', 'of the variance (the kernel said 0.9125)')
rowcos = np.abs((P_mine * P_ship).sum(1))
print('my directions against the shipped projection: |cos| of each row: min', round(float(rowcos.min()), 4), 'median', round(float(np.median(rowcos)), 6),
      '| subspace shared', round(float(np.linalg.norm(P_mine @ P_ship.T) ** 2 / 384), 6))
mu32 = mu.astype(np.float32)
print('the mean joined vector: norm^2', round(float(mu @ mu), 4), '| of tune14\'s half (as a unit vector)', round(float(2 * mu[:384] @ mu[:384]), 4),
      '| of BEREL\'s half', round(float(2 * mu[384:] @ mu[384:]), 4))
print('share of the mean inside the shipped 384 directions:', round(float(np.linalg.norm(P_ship @ mu32) ** 2 / (mu @ mu)), 4))
print('energy (second moment) the shipped projection keeps:', round(float(np.trace(P_ship.astype(np.float64) @ S @ P_ship.T.astype(np.float64))), 4),
      '| the best 384 directions for it (uncentred PCA):', round(float(val_u[:384].sum()), 4))
print('component spread: std of the 1st / 384th shipped direction', round(float(math.sqrt(val_c[0] / val_c[383])), 1))
chk = np.sort(np.random.default_rng(1).choice(N, size=100_000, replace=False))
X = lib.joined_at(chk)
nrm = np.linalg.norm(X @ P_ship.T, axis=1)
print('norm of a projected line before normalizing: mean', round(float(nrm.mean()), 4), 'p1', round(float(np.percentile(nrm, 1)), 4), 'min', round(float(nrm.min()), 4))
# the int8 of a projected vector: cosine with the float one, with and without a rotation that evens the components
rng = np.random.default_rng(7)
R = np.linalg.qr(rng.standard_normal((384, 384)))[0].astype(np.float32)
pf = unit(X @ P_ship.T)
def i8cos(v):
    q = unit(quantize_int8(v).astype(np.float32)); return (q * v).sum(1)
c1, c2 = i8cos(pf), i8cos(pf @ R.T)
print('int8 of a projected line, cosine with the float: mean', round(float(c1.mean()), 5), 'min', round(float(c1.min()), 5),
      '| rotated first: mean', round(float(c2.mean()), 5), 'min', round(float(c2.min()), 5))
del X, pf

# other fits
fits = {}
for seed in (1, 2):
    pos = np.sort(np.random.default_rng(seed).choice(N, size=200_000, replace=False))
    m, s = moments(pos); fits[f'seed {seed}'] = (m, s)
pos = np.sort(np.random.default_rng(3).choice(N, size=1_000_000, replace=False))
fits['1,000,000 lines'] = moments(pos)
con = sqlite3.connect('file:build/library/seforim.db?mode=ro', uri=True)
base_books = [b for (b,) in con.execute('SELECT id FROM book WHERE isBaseBook = 1')]
base_lines = np.array([i for (i,) in con.execute(f"SELECT id FROM line WHERE bookId IN ({','.join(map(str, base_books))})")], dtype=np.int64)
bpos = np.nonzero(np.isin(lib.ids, base_lines))[0]
print(f'[{time.time() - t0:.0f}s] base-book lines in the index:', len(bpos))
mb, Sb = moments(bpos)
fits['base books only'] = (mb, Sb)
fits['half base, half all'] = ((mb + mu) / 2, (Sb + S) / 2)
print(f'[{time.time() - t0:.0f}s] fits done')

variants = {}
variants['full 1,152 (no projection)'] = lambda X: X
variants['SHIPPED: centred directions, no centring'] = lambda X: unit(X @ P_ship.T)
variants['shipped, centred (x - mean)'] = lambda X: unit((X - mu32) @ P_ship.T)
Pu = vec_u[:384]
variants['uncentred PCA (second moment)'] = lambda X: unit(X @ Pu.T)
for name, (m, s) in fits.items():
    _, v = eig(s - np.outer(m, m)); Pf = v[:384]
    variants[f'fit: {name}'] = (lambda Pf: lambda X: unit(X @ Pf.T))(Pf)
    if name == 'base books only':
        m32 = m.astype(np.float32)
        variants[f'fit: {name}, centred'] = (lambda Pf, m32: lambda X: unit((X - m32) @ Pf.T))(Pf, m32)
for d in (256, 512, 768):
    Pd = vec_c[:d]
    variants[f'{d} dimensions'] = (lambda Pd: lambda X: unit(X @ Pd.T))(Pd)
for wa in (0.4, 0.6):
    c = np.concatenate([np.full(384, math.sqrt(2 * wa)), np.full(768, math.sqrt(2 * (1 - wa)))])
    Sw, mw = S * np.outer(c, c), mu * c
    _, v = eig(Sw - np.outer(mw, mw)); Pw = v[:384]; c32 = c.astype(np.float32)
    variants[f'weight of tune14 {wa}'] = (lambda Pw, c32: lambda X: unit((X * c32) @ Pw.T))(Pw, c32)
    variants[f'weight of tune14 {wa}, full 1,152'] = (lambda c32: lambda X: X * c32)(c32)
# what each half alone gives (the fusion's parts), for scale
variants['tune14 alone (384)'] = lambda X: unit(X[:, :384])
variants['BEREL alone (768)'] = lambda X: unit(X[:, 384:])

import os
tests = load_tests(lib, which=set(os.environ['TESTS'].split(',')) if os.environ.get('TESTS') else None)
print(f'[{time.time() - t0:.0f}s] tests loaded:', ', '.join(f'{t.name}: {t.n}' for t in tests))
results = {}
for vname, f in variants.items():
    results[vname] = {t.name: t.result(f) for t in tests}
    print(f'[{time.time() - t0:.0f}s] {vname}', flush=True)
# int8 documents, as the pack holds them (queries float), with and without the rotation
class I8:
    def __init__(self, rot=None): self.rot = rot
    def __call__(self, X):
        v = unit(X @ P_ship.T)
        if self.rot is not None: v = v @ self.rot.T
        return v
for vname, rot in (('shipped, int8 lines (the pack)', None), ('shipped, rotated, int8 lines', R)):
    res = {}
    for t in tests:
        D0, Q0 = t.D, t.Q
        f = I8(rot)
        Dq = unit(quantize_int8(f(D0)).astype(np.float32)); Qf = f(Q0)
        t.D, t.Q = Dq, Qf
        res[t.name] = t.result(lambda X: X)
        t.D, t.Q = D0, Q0
    results[vname] = res
    print(f'[{time.time() - t0:.0f}s] {vname}', flush=True)

base = 'SHIPPED: centred directions, no centring'
out = {}
print('\nvariant | ' + ' | '.join(t.name for t in tests))
for vname, res in results.items():
    cells = []
    for t in tests:
        r, b = res[t.name], results[base][t.name]
        second = 'ten' if 'ten' in r else 'source'
        oa = int((b['first'] & ~r['first']).sum()); ob = int((r['first'] & ~b['first']).sum())
        mark = '*' if abs(oa - ob) > 2 * math.sqrt(oa + ob) and oa + ob > 0 else ''
        cells.append(f"{int(r['first'].sum())}/{int(r[second].sum())} ({oa}:{ob}{mark})")
        out.setdefault(vname, {})[t.name] = {'first': int(r['first'].sum()), second: int(r[second].sum()), 'only_shipped': oa, 'only_variant': ob}
    print(f'{vname} | ' + ' | '.join(cells))
json.dump(out, open('build/review/projection-results' + ('-' + os.environ['TESTS'].replace(',', '-') if os.environ.get('TESTS') else '') + '.json', 'w'), indent=1)
print('(first / ten-or-source; in brackets against the shipped projection: only the shipped : only the variant, * above the noise)')

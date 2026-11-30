"""Review check: each judged search's exact first lines of the dense side IN THE SCOPE THE SEARCH RAN IN (base books,
or all books), for pack 5 and the joint pack: how many are among the search's pool candidates, and how many judged."""
import json, csv, sys, collections, sqlite3
from pathlib import Path
import numpy as np
sys.path.insert(0, 'eval-pool')
from pack_ranks import query_embedder

con = sqlite3.connect('file:build/library/seforim.db?mode=ro', uri=True)
base_books = {b for (b,) in con.execute('SELECT id FROM book WHERE isBaseBook = 1')}
lb = np.array(con.execute('SELECT id, bookId FROM line').fetchall(), dtype=np.int64)
line_base = dict(zip(lb[:, 0].tolist(), np.isin(lb[:, 1], list(base_books)).tolist()))
spec = json.load(open('build/enc3-data/pool.json', encoding='utf-8'))['searches']
grades = collections.defaultdict(dict)
for r in csv.DictReader(open('judge/k/grades.tsv', encoding='utf-8'), delimiter='\t'):
    grades[r['qid']][int(r['lineId'])] = int(r['grade'])
ok = {r['qid'] for r in csv.DictReader(open('judge/k/status.tsv', encoding='utf-8'), delimiter='\t') if r['status'] == 'ok'}
searches = [s for s in spec if s['key'].split('/')[1] in ok]
scope = [all(line_base[c] for c in s['candidates']) for s in searches]
print(len(searches), 'ok searches;', sum(scope), 'ran in the base books alone,', len(scope) - sum(scope), 'in all books')
K = 150
res = {}
for name, V, M in (('pack5', 'build/kaggle-output/int8/vectors-int8', 'build/kaggle-output/int8/model-tuned'),
                   ('pack6', 'build/kaggle-output/joint5/vectors-joint', 'build/model-joint5')):
    V = Path(V)
    count, dim = (int(x) for x in (V / 'meta.txt').read_text().split())
    ids = np.fromfile(V / 'ids.i64', dtype='<i8')
    vecs = np.memmap(V / 'vecs.i8', dtype=np.int8, mode='r', shape=(count, dim))
    is_base = np.array([line_base[int(i)] for i in ids])
    embed = query_embedder(Path(M))
    Q = np.stack([embed(s['query']) for s in searches]).astype(np.float32)
    sb = np.array(scope)
    best_s = np.full((len(searches), K), -9, dtype=np.float32); best_i = np.zeros((len(searches), K), dtype=np.int64)
    STEP = 200_000
    for start in range(0, count, STEP):
        v = vecs[start:start + STEP].astype(np.float32)
        v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
        sc = Q @ v.T
        nb = ~is_base[start:start + STEP]
        sc[np.ix_(sb, nb)] = -9                      # a base-scope search sees base lines only
        top = np.argpartition(-sc, K, axis=1)[:, :K]
        cs = np.concatenate([best_s, np.take_along_axis(sc, top, 1)], 1); ci = np.concatenate([best_i, ids[start:start + STEP][top]], 1)
        o = np.argsort(-cs, axis=1, kind='stable')[:, :K]
        best_s, best_i = np.take_along_axis(cs, o, 1), np.take_along_axis(ci, o, 1)
    res[name] = {s['key']: [int(x) for x in best_i[k]] for k, s in enumerate(searches)}
    print(name, 'base vectors in the index:', int(is_base.sum()), flush=True)
json.dump({'scope': {s['key']: b for s, b in zip(searches, scope)}, **res}, open('build/review/scope-top150.json', 'w'))
for name in ('pack5', 'pack6'):
    for k in (1, 3, 6, 10, 150):
        inc = [len(set(res[name][s['key']][:k]) & set(s['candidates'])) for s in searches]
        jud = [len(set(res[name][s['key']][:k]) & set(grades[s['key'].split('/')[1]])) for s in searches]
        print(f'{name}: exact first {k} in scope: in the pool candidates {sum(inc)/(k*len(searches)):.0%}, judged {sum(jud)/(k*len(searches)):.0%}')
    first = [grades[s['key'].split('/')[1]].get(res[name][s['key']][0]) for s in searches]
    c = collections.Counter('unjudged' if g is None else ('good' if g >= 2 else 'bad') for g in first)
    print(f'{name}: the dense side\'s first line in scope: {dict(c)}')
both = [(grades[s['key'].split('/')[1]].get(res['pack5'][s['key']][0]), grades[s['key'].split('/')[1]].get(res['pack6'][s['key']][0])) for s in searches]
bj = [(a, b) for a, b in both if a is not None and b is not None]
print('both first lines judged:', len(bj), '| pack5 good', sum(a >= 2 for a, b in bj), '| joint good', sum(b >= 2 for a, b in bj),
      '| only pack5', sum(a >= 2 > b for a, b in bj), '| only joint', sum(b >= 2 > a for a, b in bj))
print('same first line in scope:', sum(res['pack5'][s['key']][0] == res['pack6'][s['key']][0] for s in searches),
      '| shared of first ten:', round(float(np.mean([len(set(res['pack5'][s['key']][:10]) & set(res['pack6'][s['key']][:10])) for s in searches])), 1),
      '| shared of the 150:', round(float(np.mean([len(set(res['pack5'][s['key']]) & set(res['pack6'][s['key']])) for s in searches])), 1))

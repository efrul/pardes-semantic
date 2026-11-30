"""The 229 judged searches' lines scored by tune14, berel1 and the published Daas-P256, each embedding the query and
the lines itself with its int8 or compressed graph (the review's section 10). Writes the scores; counts come from them.

    python eval-pool/review-2026-11-30/outside_model_judged.py
"""
import json, csv, collections, math, sys, time
import numpy as np
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from outside_model_lib import models, Lines
spec = json.load(open('build/review/judge2-measure.json', encoding='utf-8'))['searches']
grades = collections.defaultdict(dict)
for r in csv.DictReader(open('judge/k/grades.tsv', encoding='utf-8'), delimiter='\t'):
    grades['judged/' + r['qid']][int(r['lineId'])] = int(r['grade'])
ids = np.fromfile('build/kaggle-output/joint5/vectors-joint/ids.i64', dtype='<i8'); have = set(ids.tolist())
lines = sorted({c for s in spec for c in s['candidates'] if c in have})
L = Lines(); texts = {l: L.text(l) for l in lines}
M = models(); sc = {}
for name, m in M.items():
    t0 = time.time()
    D = {l: m.doc(texts[l]) for l in lines}
    Q = {s['key']: m.query(s['query']) for s in spec}
    sc[name] = {s['key']: {l: float(D[l] @ Q[s['key']]) for l in s['candidates'] if l in have} for s in spec}
    print(name, f'{time.time() - t0:.0f} s', flush=True)
json.dump(sc, open('build/review/judge2-scores-outside.json', 'w'))

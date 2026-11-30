"""The review's inputs, built from what a session restores (RUN5_PLAN.md, "לסשן הבא"): the second judging's spec
(the 229 ok searches with their judged lines), and both parts' query vectors of every test's queries, unprojected,
by the pack's int8 models as pack_ranks.py embeds a query. The searches' text comes from the pool.json of the
private dataset pardes-semantic-enc3-data (build/enc3-data/pool.json) and stays in build/.

    python eval-pool/review-2026-11-30/prepare.py
"""
import collections, csv, json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, 'eval-pool')
from pack_ranks import query_model

OUT = Path('build/review'); OUT.mkdir(parents=True, exist_ok=True)
pool = json.load(open('build/enc3-data/pool.json', encoding='utf-8'))['searches']
lines = collections.defaultdict(list)
for r in csv.DictReader(open('judge/k/grades.tsv', encoding='utf-8'), delimiter='\t'):
    lines[r['qid']].append(int(r['lineId']))
ok = {r['qid'] for r in csv.DictReader(open('judge/k/status.tsv', encoding='utf-8'), delimiter='\t') if r['status'] == 'ok'}
kept = [s for s in pool if s['key'].split('/')[1] in ok]
for name, order in (('judge2-measure.json', sorted), ('judge2-measure-order.json', list)):      # by id, and in the grades' order
    spec = [{'key': s['key'], 'query': s['query'], 'candidates': order(lines[s['key'].split('/')[1]])} for s in kept]
    (OUT / name).write_text(json.dumps({'searches': spec}, ensure_ascii=False), 'utf-8')
print(len(kept), 'searches,', sum(len(lines[s['key'].split('/')[1]]) for s in kept), 'judged lines')

M = Path('build/model-joint5')
parts = [query_model(M / n, json.loads((M / n / 'pardes-model.json').read_text('utf-8'))) for n in 'ab']
sets = {'judge2': [(s['key'], s['query']) for s in pool]}
for name in ('collection', 'micropedia', 'encyclopedia'):
    rows = [json.loads(l) for l in open(f'build/train/{name}-pairs-test.jsonl', encoding='utf-8')]
    sets[name] = [(str(r['line']), r['anchor']) for r in rows]
for name, qs in sets.items():
    t0 = time.time()
    a = np.stack([parts[0](q) for _, q in qs]).astype(np.float32)
    b = np.stack([parts[1](q) for _, q in qs]).astype(np.float32)
    np.savez(OUT / f'q-{name}.npz', keys=np.array([k for k, _ in qs]), a=a, b=b)
    print(name, len(qs), f'{time.time() - t0:.0f} s', flush=True)

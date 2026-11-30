"""Review: the static table for meaning highlights, measured again and further than eval-pool/probes/static_highlights.py's
agree: (1) the same agreement with tune14, (2) with the table as int8 (as it would ship), (3) the gap chosen on half
of the searches and measured on the other half, (4) where the lines that disagree are (their passages' count, the
score gap of tune14 itself between its pick and the table's), (5) a private sample of disagreeing lines for a blind
reading (build/review/highlight-cases.json: text, never to be published)."""
import json, sys, time, sqlite3, random
import numpy as np
sys.path[:0] = ['eval-pool/probes', '.']
import static_highlights as sh

spec = json.load(open('build/review/judge2-measure-order.json', encoding='utf-8'))['searches']
tok = sh.tokenizer()
table = np.load('build/work/static-table-100k-f16.npy').astype(np.float32)
con = sqlite3.connect('file:build/library/seforim.db?mode=ro', uri=True)
cases = []
for qi, s in enumerate(spec):
    cands = list(dict.fromkeys(s['candidates']))[:12]
    rows = con.execute(f"SELECT id, content FROM line WHERE id IN ({','.join('?' * len(cands))})", cands).fetchall()
    for lid, content in rows:
        line = sh.plain_line(content)
        ranges = sh.split(line)
        if len(ranges) > 1:
            cases.append((qi, lid, line, ranges[:32]))
print(len(spec), 'searches,', len(cases), 'lines of more than one passage', flush=True)
queries = sh.embed_texts([s['query'] for s in spec], 'query')
texts = [line[a:b + 1] for _, _, line, ranges in cases for a, b in ranges]
t0 = time.time()
mv_all = sh.embed_texts(texts, 'document')
print(len(texts), 'passages; tune14', round(time.time() - t0), 's', flush=True)
ids = sh.pieces(tok, texts)
def static_vectors(tab):
    return sh.unit(np.stack([tab[x].mean(axis=0) if x else np.zeros(tab.shape[1], np.float32) for x in ids]))
t0 = time.time(); sv_f = static_vectors(table); print('the table', round(time.time() - t0, 2), 's')
peak = np.abs(table).max(axis=1, keepdims=True); peak[peak == 0] = 1
table_i8 = np.round(table / peak * 127).astype(np.int8)          # per row, as the index's vectors are quantized
sv_i8 = static_vectors(sh.unit(table_i8.astype(np.float32)) * np.linalg.norm(table, axis=1, keepdims=True))   # the row's length kept beside it
sv_i8n = static_vectors(sh.unit(table_i8.astype(np.float32)))    # each row at unit length: the lengths dropped
def run(sv, label):
    rows, k = [], 0
    for qi, lid, line, ranges in cases:
        n = len(ranges); q = queries[qi]
        m, s = mv_all[k:k + n] @ q, sv[k:k + n] @ q
        chosen = int(np.argmax(m)); order = np.argsort(-s)
        rows.append({'qi': qi, 'lid': lid, 'n': n, 'chosen': chosen, 'static': int(order[0]), 'margin': float(s[order[0]] - s[order[1]]),
                     'in3': chosen in order[:3].tolist(), 'model_gap': float(m[chosen] - m[order[0]]), 'k': k})
        k += n
    total = len(rows)
    print(f"{label}: the table alone picks tune14's passage in {sum(r['static'] == r['chosen'] for r in rows)} of {total} "
          f"({100 * sum(r['static'] == r['chosen'] for r in rows) / total:.1f}%); among its first three {100 * sum(r['in3'] for r in rows) / total:.1f}%")
    return rows
rows = run(sv_f, 'float table')
run(sv_i8, 'int8 table, lengths kept'); run(sv_i8n, 'int8 table, lengths dropped')
def gate(rs, t):
    alone = [r for r in rs if r['margin'] >= t]; rest = [r for r in rs if r['margin'] < t]
    agreed = sum(r['static'] == r['chosen'] for r in alone) + sum(r['in3'] for r in rest)
    read = sum(min(3, r['n']) for r in rest); allp = sum(r['n'] for r in rs)
    return len(alone) / len(rs), agreed / len(rs), read / allp
for t in (0.02, 0.04, 0.06, 0.08, 0.10, 0.12):
    a, g, c = gate(rows, t); print(f'  gap {t:.2f}: decides alone {a:.0%}, all lines agreeing {g:.1%}, tune14 reads {c:.0%} of the passages')
# the gap chosen on one half of the searches, measured on the other
half = {qi for qi in range(len(spec)) if qi % 2 == 0}
A, B = [r for r in rows if r['qi'] in half], [r for r in rows if r['qi'] not in half]
for name, fit, held in (('even -> odd', A, B), ('odd -> even', B, A)):
    a, g, c = gate(held, 0.08); print(f'  held-out half ({name}), gap 0.08: all lines agreeing {g:.1%}, tune14 reads {c:.0%}')
# where the disagreements are, with the gap of 0.08
final = []
for r in rows:
    pick = r['static'] if r['margin'] >= 0.08 else (r['chosen'] if r['in3'] else None)
    if pick is None:   # tune14 picks among the table's first three, which lack its own pick
        k, n = r['k'], r['n']; q = queries[r['qi']]
        o = np.argsort(-(sv_f[k:k + n] @ q))[:3]; pick = int(o[np.argmax(mv_all[k:k + n][o] @ q)])
    final.append(pick)
dis = [(r, p) for r, p in zip(rows, final) if p != r['chosen']]
print(f"  lines whose highlight changes when tune14's choice arrives (the table showed another first): {sum(1 for r, p in zip(rows, final) if r['margin'] < 0.08 and p != r['static'])} of {len(rows)}")
print(f'with the gap of 0.08: {len(dis)} of {len(rows)} lines get another passage than tune14\'s ({100 * len(dis) / len(rows):.1f}%)')
gaps = np.array([float(mv_all[r['k'] + r['chosen']] @ queries[r['qi']] - mv_all[r['k'] + p] @ queries[r['qi']]) for r, p in dis])
print('  tune14\'s own score gap between its passage and the one shown instead: median', round(float(np.median(gaps)), 3),
      '| under 0.02:', int((gaps < 0.02).sum()), '| over 0.10:', int((gaps > 0.10).sum()))
allgap = np.array([float(np.sort(mv_all[r['k']:r['k'] + r['n']] @ queries[r['qi']])[-1] - np.sort(mv_all[r['k']:r['k'] + r['n']] @ queries[r['qi']])[-2]) for r in rows])
print('  for scale, tune14\'s gap between its first and second passage over all lines: median', round(float(np.median(allgap)), 3), '| under 0.02:', f'{(allgap < 0.02).mean():.0%}')
print('  searches with at least one changed line:', len({r['qi'] for r, _ in dis}), 'of', len({r['qi'] for r in rows}))
print('  passages per line: disagreeing', round(float(np.mean([r['n'] for r, _ in dis])), 1), '| all', round(float(np.mean([r['n'] for r in rows])), 1))
random.Random(11).shuffle(dis)
sample = []
for r, p in dis[:60]:
    qi, lid, line, ranges = next(c for c in cases if c[1] == r['lid'] and c[0] == r['qi'])
    a, b = ranges[r['chosen']], ranges[p]
    flip = random.Random(r['lid']).random() < 0.5
    one, two = (line[a[0]:a[1] + 1], line[b[0]:b[1] + 1]) if not flip else (line[b[0]:b[1] + 1], line[a[0]:a[1] + 1])
    sample.append({'query': spec[qi]['query'], 'A': one, 'B': two, 'tune14_is': 'B' if flip else 'A', 'line': lid, 'alone': r['margin'] >= 0.08})
json.dump(sample, open('build/review/highlight-cases.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('  a private sample of', len(sample), 'disagreeing lines written for a blind reading')

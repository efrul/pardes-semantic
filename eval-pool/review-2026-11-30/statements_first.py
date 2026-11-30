"""Review: the 10,000-statement test counts one line a statement, the one the encyclopedia cites; another line that says
the same counts as a miss. With the joint index: (1) where the cited line is, (2) what is first when it is not (a line
beside it, the same text elsewhere, another line of the book, another book), (3) a private sample of 50 statements
whose first line is another line, for reading whether it says what the statement says too
(build/review/enc/sample.txt: text, never to be published), (4) the verdicts of that reading, statements-sample.tsv
(ids and letters), counted: Y the first line says what the statement says, P the same sugya or topic without the
statement itself, N unrelated.

    python eval-pool/review-2026-11-30/statements_first.py
"""
import collections, csv, json, math, random, sqlite3, sys
from pathlib import Path
import numpy as np
sys.path[:0] = ['judge', '.']
from embed_corpus import strip_number
from make_batches import key, plain
from pardes_semantic.clean import clean

HERE = Path(__file__).resolve().parent
OUT = Path('build/review/enc')
SEED, SIZE = 30112, 50

rows = [json.loads(l) for l in open('build/train/encyclopedia-pairs-test.jsonl', encoding='utf-8')]
cands = json.load(open('build/train/encyclopedia-pairs-test-cands.json'))
V = 'build/kaggle-output/joint5/vectors-joint'
count, dim = (int(x) for x in open(f'{V}/meta.txt').read().split())
ids = np.fromfile(f'{V}/ids.i64', dtype='<i8')
vecs = np.memmap(f'{V}/vecs.i8', dtype=np.int8, mode='r', shape=(count, dim))
order = np.argsort(ids, kind='stable'); sid = ids[order]
c = np.array(sorted(set(cands)), dtype=np.int64)
pos = np.minimum(np.searchsorted(sid, c), len(sid) - 1); ok = sid[pos] == c
docs = c[ok]; at = order[pos[ok]]
# the index's rows read in the file's order, then put back in docs' order
D = vecs[np.sort(at)].astype(np.float32)[np.argsort(np.argsort(at))]
D /= np.linalg.norm(D, axis=1, keepdims=True)
where = {int(d): i for i, d in enumerate(docs)}
z = np.load('build/review/q-encyclopedia.npz', allow_pickle=True)   # prepare.py: each statement by the pack's two parts
P = np.fromfile('build/model-joint5/projection.f32', dtype='<f4').reshape(384, 1152)
Q = (np.concatenate([z['a'], z['b']], axis=1) / np.sqrt(2)) @ P.T
Q /= np.linalg.norm(Q, axis=1, keepdims=True)

keep = [i for i, row in enumerate(rows) if row['line'] in where]
true = np.array([where[rows[i]['line']] for i in keep])
place = np.empty(len(keep), dtype=np.int64); top = np.empty(len(keep), dtype=np.int64)
for s in range(0, len(keep), 500):
    sc = Q[keep[s:s + 500]] @ D.T
    place[s:s + 500] = (sc > sc[np.arange(sc.shape[0]), true[s:s + 500]][:, None]).sum(1) + 1
    top[s:s + 500] = sc.argmax(1)
n = len(keep)
print(n, 'statements,', len(docs), 'candidate lines. The cited line:')
for label, last in (('first', 1), ('in the first three', 3), ('in the first ten', 10), ('in the first hundred', 100)):
    print(f'  {label}: {int((place <= last).sum())} ({100 * (place <= last).mean():.1f}%)')
print(f'  past place 1,000: {int((place > 1000).sum())} ({100 * (place > 1000).mean():.1f}%)')

con = sqlite3.connect('file:build/library/seforim.db?mode=ro', uri=True)
def info(line):
    query = 'SELECT bookId, lineIndex, content FROM line WHERE id = ?'
    book, index, content = con.execute(query, (int(line),)).fetchone()
    return book, index, strip_number(clean(content))
kinds = collections.Counter(); other = []
for k in range(n):
    if place[k] == 1:
        continue
    cb, ci, ct = info(docs[true[k]]); tb, ti, tt = info(docs[top[k]])
    if tt == ct: kinds['another line with the very same text'] += 1
    elif tb == cb and abs(ti - ci) <= 1: kinds['the line just before or after the cited one'] += 1
    elif tb == cb and abs(ti - ci) <= 5: kinds['2 to 5 lines from the cited one'] += 1
    elif tb == cb: kinds['another line of the same book'] += 1; other.append(k)
    else: kinds['a line of another book'] += 1; other.append(k)
print('When the cited line is not first,', int((place > 1).sum()), 'statements, the first line is:')
for name in ('a line of another book', 'another line of the same book', '2 to 5 lines from the cited one',
             'the line just before or after the cited one', 'another line with the very same text'):
    print(f'  {name}: {kinds[name]} ({100 * kinds[name] / n:.1f}%)')

# The sample for reading: the statement, the line ranked first, the cited line. Text: under build/ only
pick = sorted(random.Random(SEED).sample(other, SIZE))
def show(line, wanted):
    query = 'SELECT l.content, l.heRef, b.title FROM line l JOIN book b ON b.id = l.bookId WHERE l.id = ?'
    content, ref, title = con.execute(query, (int(line),)).fetchone()
    words = plain(content).split()
    if len(words) <= 60:
        return f'{ref or title} ({len(words)}w): ' + ' '.join(words)
    hits = [i for i, w in enumerate(words) if any(x in key(w) for x in wanted)]
    best = max(hits, key=lambda i: sum(1 for j in hits if i <= j < i + 40), default=0)
    start = max(0, best - 8)
    return f'{ref or title} ({len(words)}w): […] ' + ' '.join(words[start:start + 50]) + ' […]'
out = []
for number, k in enumerate(pick, 1):
    row = rows[keep[k]]
    wanted = {key(w) for w in plain(row['anchor']).split() if len(key(w)) >= 3}
    out.append(f"## {number}. {row['anchor']}\n   FIRST: {show(docs[top[k]], wanted)}\n"
               f"   CITED (place {int(place[k])}): {show(docs[true[k]], wanted)}")
OUT.mkdir(parents=True, exist_ok=True)
(OUT / 'sample.txt').write_text('\n\n'.join(out) + '\n', 'utf-8')
print(f'A private sample of {SIZE} of the {len(other)} statements whose first line is another line: {OUT}/sample.txt')

# The reading of 2026-11-30, checked against the sample drawn here
read = list(csv.DictReader(open(HERE / 'statements-sample.tsv', encoding='utf-8'), delimiter='\t'))
drawn = [(keep[k], int(docs[true[k]]), int(place[k]), int(docs[top[k]])) for k in pick]
assert [(int(r['statement']), int(r['citedLine']), int(r['place']), int(r['firstLine'])) for r in read] == drawn, \
    'statements-sample.tsv is of another sample'
said = collections.Counter(r['verdict'] for r in read)
print(f"The reading: the first line says the statement too in {said['Y']} of {SIZE}, the same sugya without the "
      f"statement itself in {said['P']}, unrelated in {said['N']}")
def wilson(hits, of, zed=1.96):
    p = hits / of; mid = (p + zed * zed / (2 * of)) / (1 + zed * zed / of)
    half = zed * math.sqrt(p * (1 - p) / of + zed * zed / (4 * of * of)) / (1 + zed * zed / of)
    return mid - half, mid + half
first = int((place == 1).sum())
low, high = wilson(said['Y'], SIZE)
share = lambda rate: 100 * (first + rate * len(other)) / n
print(f"  so a first line that says the statement: about {share(said['Y'] / SIZE):.0f}% of the statements, not "
      f"{100 * first / n:.0f}% (95%: {share(low):.0f}% to {share(high):.0f}%)")
deep = [r for r in read if int(r['place']) > 1000]
print(f"  the cited line past place 1,000 in {len(deep)} of {SIZE}; "
      f"of them the first line says the statement in {sum(r['verdict'] == 'Y' for r in deep)}")

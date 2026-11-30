"""The 229 judged searches (judge/k), pack 5 against the joint pack, checked further than results-joint.md:
(1) the searches by whether a training question is near them (judge/near_training.py's rule: half the words shared,
or a good line that is a training pair's positive), (2) similar searches counted as one, (3) the query quantized to
int8 as the app sends it. Prints counts only.

    python eval-pool/pack_ranks.py --spec build/review/judge2-measure.json --vectors <pack 5's vectors-int8> \
        --model <pack 5's model> --out build/review/ranks-pack5.json      # and the joint pack as ranks-pack6.json
    python eval-pool/review-2026-11-30/judged_checks.py
"""
import collections, csv, itertools, json, math, random, re, sqlite3, sys
import numpy as np
sys.path.insert(0, '.')
from build_train_pairs import MAX_PASSAGE_WORDS
from pardes_semantic.clean import clean


def letters(s):
    return " ".join(re.sub(r"[^א-תa-z0-9 ]", " ", s.lower()).split())


spec = json.load(open('build/review/judge2-measure.json', encoding='utf-8'))['searches']
grades = collections.defaultdict(dict)
for r in csv.DictReader(open('judge/k/grades.tsv', encoding='utf-8'), delimiter='\t'):
    grades['judged/' + r['qid']][int(r['lineId'])] = int(r['grade'])
r5, r6 = (json.load(open(f'build/review/ranks-pack{n}.json')) for n in (5, 6))


def good(r, k):
    return [grades[k][x] for x in r[k]['ids'] if x in grades[k]][0] >= 2


def pair(keys):
    a, b = sum(good(r5, k) for k in keys), sum(good(r6, k) for k in keys)
    oa = sum(good(r5, k) and not good(r6, k) for k in keys); ob = sum(good(r6, k) and not good(r5, k) for k in keys)
    return f'{len(keys)} searches; first good: pack 5 {a}, joint {b}; only pack 5 {oa}, only joint {ob}, noise {2 * math.sqrt(oa + ob):.1f}'


print('all:', pair([s['key'] for s in spec]))

# (1) near the training questions of tune14 and berel1 (the four files of the run's private dataset)
train = []
for f in ('build/tune14-data/feedback.jsonl', 'build/tune14-data/questions.jsonl', 'build/train/collection-pairs-neg.jsonl',
          'build/train/micropedia-pairs-neg.jsonl'):
    for line in open(f, encoding='utf-8'):
        p = json.loads(line); train.append((p['anchor'], p['positive']))
by_positive, words_of = collections.defaultdict(set), {}
for anchor, positive in train:
    by_positive[positive].add(anchor); words_of[anchor] = set(letters(anchor).split())
con = sqlite3.connect('file:build/library/seforim.db?mode=ro', uri=True)


def passage(line_id):
    (content,) = con.execute('SELECT content FROM line WHERE id = ?', (line_id,)).fetchone()
    return " ".join(clean(content or "").split()[:MAX_PASSAGE_WORDS])


by_words, by_line = {}, {}
for s in spec:
    w = set(letters(s['query']).split())
    by_words[s['key']] = any(o and len(w & o) / len(w | o) >= 0.5 for o in words_of.values())
    by_line[s['key']] = any(by_positive.get(passage(line)) for line, g in grades[s['key']].items() if g >= 2)
print('no training question near:', pair([k for k in by_words if not by_words[k] and not by_line[k]]))
print('near by words only:', pair([k for k in by_words if by_words[k] and not by_line[k]]))
print('a good line is a training positive:', pair([k for k in by_words if by_line[k]]))

# (2) similar searches (half their words shared) as one cluster
W = [set(letters(s['query']).split()) for s in spec]
near = collections.defaultdict(set)
for i, j in itertools.combinations(range(len(W)), 2):
    if W[i] and W[j] and len(W[i] & W[j]) / len(W[i] | W[j]) >= 0.5:
        near[i].add(j); near[j].add(i)
seen, clusters = set(), []
for i in range(len(W)):
    if i in seen:
        continue
    stack, comp = [i], set()
    while stack:
        x = stack.pop()
        if x not in comp:
            comp.add(x); stack.extend(near[x] - comp)
    seen |= comp; clusters.append(sorted(comp))
net = [sum(good(r6, spec[i]['key']) - good(r5, spec[i]['key']) for i in c) for c in clusters]
b, c = sum(n < 0 for n in net), sum(n > 0 for n in net)
print(f'{len(clusters)} clusters of similar searches (largest {max(map(len, clusters))}): pack 5 ahead in {b}, the joint in {c}, noise {2 * math.sqrt(b + c):.1f}')
rng = random.Random(1)
boot = [sum(net[rng.randrange(len(net))] for _ in net) for _ in range(4000)]
print(f'bootstrap over the clusters: the joint ahead by {sum(net)} searches, 95% between {np.percentile(boot, 2.5):.0f} and {np.percentile(boot, 97.5):.0f}')

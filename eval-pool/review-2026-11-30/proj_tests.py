"""Review: the tests as (joined query vectors, joined doc vectors, how to score), for any projection of the 1,152
joined dimensions. Counts only come out of it."""
import csv, json, re, collections
import numpy as np
from proj_lib import Library, unit

HEB = re.compile('[א-ת]')


def joined_queries(a, b, hebrew, wa=0.5):
    a = unit(a) * np.float32(np.sqrt(wa))
    b = unit(b) * np.float32(np.sqrt(1 - wa))
    b = np.where(np.asarray(hebrew)[:, None], b, 0)        # hebrewOnly: BEREL left out of a query without a Hebrew letter
    return np.hstack([a, b]).astype(np.float32)


class Target:
    """Each query's own line among the test's candidates: first place and first ten."""
    def __init__(self, name, lib, cands, lines, qa, qb, hebrew, wa=0.5):
        self.name = name
        found, self.D = lib.lines(cands, wa)
        docs = np.asarray(cands, dtype=np.int64)[found]
        where = {int(d): k for k, d in enumerate(docs)}
        keep = np.array([int(l) in where for l in lines])
        self.true = np.array([where[int(l)] for l in np.asarray(lines)[keep]])
        self.Q = joined_queries(qa[keep], qb[keep], np.asarray(hebrew)[keep], wa)
        self.n = int(keep.sum())

    def places(self, f):
        D, Q = f(self.D), f(self.Q)
        place = np.empty(self.n, dtype=np.int64)
        for s in range(0, self.n, 1500):
            sc = Q[s:s + 1500] @ D.T
            true = sc[np.arange(sc.shape[0]), self.true[s:s + 1500]]
            place[s:s + 1500] = (sc > true[:, None]).sum(1) + 1
        return place

    def result(self, f):
        p = self.places(f)
        return {'first': p == 1, 'ten': p <= 10}


class Judged:
    """Each search's judged lines ordered by the model: the first is good (2 or 3)."""
    def __init__(self, name, lib, searches, grades, Q, wa=0.5):
        # searches: [(key, candidate line ids)], grades: {key: {line: grade}}, Q: joined queries in the searches' order
        self.name, self.Q = name, Q
        all_ids = sorted({int(c) for _, cs in searches for c in cs})
        found, self.D = lib.lines(all_ids, wa)
        row = {d: k for k, d in enumerate(np.asarray(all_ids)[found].tolist())}
        self.cases = []
        for (key, cs) in searches:
            ids = [c for c in dict.fromkeys(int(c) for c in cs) if c in row and c in grades[key]]
            self.cases.append((np.array([row[c] for c in ids], dtype=np.int64), np.array([grades[key][c] for c in ids])))
        self.n = len(searches)

    def result(self, f):
        D, Q = f(self.D), f(self.Q)
        first, source = np.zeros(self.n, bool), np.zeros(self.n, bool)
        for i, (rows, g) in enumerate(self.cases):
            if len(rows) == 0:
                continue
            o = np.argsort(-(D[rows] @ Q[i]), kind='stable')
            first[i] = g[o[0]] >= 2
            source[i] = g[o[0]] >= 3
        return {'first': first, 'source': source}


class Crfh:
    def __init__(self, name, lib, searches, correct, Q, wa=0.5):
        self.name, self.Q = name, Q
        all_ids = sorted({int(c) for _, cs in searches for c in cs})
        found, self.D = lib.lines(all_ids, wa)
        row = {d: k for k, d in enumerate(np.asarray(all_ids)[found].tolist())}
        self.cases = []
        for key, cs in searches:
            rows = np.array([row[int(c)] for c in dict.fromkeys(cs) if int(c) in row], dtype=np.int64)
            true = row.get(correct[key])
            at = np.nonzero(rows == true)[0] if true is not None else []
            self.cases.append((rows, int(at[0]) if len(at) else None))     # the correct line's place among the rows
        self.n = len(searches)

    def result(self, f):
        D, Q = f(self.D), f(self.Q)
        first, ten = np.zeros(self.n, bool), np.zeros(self.n, bool)
        for i, (rows, true) in enumerate(self.cases):
            if true is None:
                continue
            sc = D[rows] @ Q[i]
            p = int((sc > sc[true]).sum()) + 1
            first[i], ten[i] = p == 1, p <= 10
        return {'first': first, 'ten': ten}


def grades_of(path, prefix):
    g = collections.defaultdict(dict)
    for r in csv.DictReader(open(path, encoding='utf-8'), delimiter='\t'):
        g[prefix + r['qid']][int(r['lineId'])] = int(r['grade'])
    return g


def load_tests(lib, wa=0.5, which=None):
    tests = []
    def want(n): return which is None or n in which
    # the second judging (229 ok searches), queries by the pack's int8 parts
    if want('judge2'):
        spec = json.load(open('build/review/judge2-measure.json', encoding='utf-8'))['searches']
        z = np.load('build/review/q-judge2.npz'); at = {str(k): i for i, k in enumerate(z['keys'])}
        idx = [at[s['key']] for s in spec]
        Q = joined_queries(z['a'][idx], z['b'][idx], [HEB.search(s['query']) is not None for s in spec], wa)
        tests.append(Judged('judge2 (229)', lib, [(s['key'], s['candidates']) for s in spec], grades_of('judge/k/grades.tsv', 'judged/'), Q, wa))
    for name, stem in (('collection (3,000)', 'collection-pairs-test'), ('micropedia (1,000)', 'micropedia-pairs-test'), ('encyclopedia (10,000)', 'encyclopedia-pairs-test')):
        short = name.split()[0]
        if not want(short):
            continue
        rows = [json.loads(l) for l in open(f'build/train/{stem}.jsonl', encoding='utf-8')]
        cands = json.load(open(f'build/train/{stem}-cands.json'))
        z = np.load(f'build/review/q-{short}.npz')
        tests.append(Target(name, lib, cands, [r['line'] for r in rows], z['a'], z['b'], [HEB.search(r['anchor']) is not None for r in rows], wa))
    # the pool's searches, queries by PyTorch (the saved frozen vectors)
    if want('pool'):
        za, zb = np.load('build/work/vec-tune14-base.npz'), np.load('build/work/vec-berel1-base.npz')
        assert (za['keys'] == zb['keys']).all()
        keys = [str(k) for k in za['keys']]
        ranks = json.load(open('build/work/ranks-tune14.json'))
        Qall = joined_queries(za['queries'], zb['queries'], np.ones(len(keys), bool), wa)
        def part(prefix):
            idx = [i for i, k in enumerate(keys) if k.startswith(prefix + '/')]
            return [(keys[i], ranks[keys[i]]['ids']) for i in idx], Qall[idx]
        s, Q = part('j'); tests.append(Judged('judged (451)', lib, s, grades_of('judge/grades.tsv', 'j/'), Q, wa))
        s, Q = part('real'); tests.append(Judged('eval-real (155)', lib, s, grades_of('eval-real/grades.tsv', 'real/'), Q, wa))
        s, Q = part('v1'); tests.append(Judged('eval-v1 (204)', lib, s, grades_of('eval-v1/grades.tsv', 'v1/'), Q, wa))
        s, Q = part('crfh')
        correct = {'crfh/' + r['id']: int(r['correct_line']) for r in csv.DictReader(open('eval-crfh/lines.tsv', encoding='utf-8'), delimiter='\t')}
        tests.append(Crfh('crfh1672 (422)', lib, s, correct, Q, wa))
    return tests

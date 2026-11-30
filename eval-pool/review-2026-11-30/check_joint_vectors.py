"""Review: check_vectors.py's check for the joint index (it reads only a model of one part): N random rows of the
joint vecs.i8 against their line's text embedded again by both int8 parts as documents, joined, projected."""
import json, random, sqlite3, sys
from pathlib import Path
import numpy as np, onnxruntime as ort
from tokenizers import Tokenizer
sys.path.insert(0, '.')
from embed_corpus import strip_number
from pardes_semantic.clean import clean

vec_dir, model_dir, db, n = Path('build/kaggle-output/joint5/vectors-joint'), Path('build/model-joint5'), 'build/library/seforim.db', 300
top = json.loads((model_dir / 'pardes-model.json').read_text('utf-8'))
count, dim = (int(x) for x in (vec_dir / 'meta.txt').read_text().split())
ids = np.fromfile(vec_dir / 'ids.i64', dtype='<i8')
vecs = np.memmap(vec_dir / 'vecs.i8', dtype=np.int8, mode='r', shape=(count, dim))
P = np.fromfile(model_dir / top['projection'], dtype='<f4').reshape(*top['projectionShape'])
con = sqlite3.connect(f'file:{db}?mode=ro', uri=True)
info = json.loads((vec_dir / 'embed-info.json').read_text('utf-8'))
merge, lead_max = info.get('shortMerge') or 0, info.get('mergeLead') or 3
prep = (lambda t: strip_number(clean(t))) if info.get('stripNumber') else clean
parts = []
for name in top['parts']:
    spec = json.loads((model_dir / name / 'pardes-model.json').read_text('utf-8'))
    tok = Tokenizer.from_file(str(model_dir / name / spec['tokenizer'])); tok.enable_truncation(spec['documentMaxTokens'])
    sess = ort.InferenceSession(str(model_dir / name / spec['onnx']), providers=['CPUExecutionProvider'])
    print(name, 'inputs:', [i.name for i in sess.get_inputs()], 'outputs:', [o.name for o in sess.get_outputs()], 'opset/ir: see onnx')
    parts.append((spec, tok, sess, {i.name for i in sess.get_inputs()}))

def text_of(line_id):
    book, index, content = con.execute('SELECT bookId, lineIndex, content FROM line WHERE id = ?', (line_id,)).fetchone()
    text = prep(content)
    if not merge:
        return text
    lead = []
    for k in range(1, lead_max + 1):
        row = con.execute('SELECT content FROM line WHERE bookId = ? AND lineIndex = ?', (book, index - k)).fetchone()
        t = prep(row[0] or '') if row else ''
        if not t or len(t.split()) > merge:
            break
        lead.insert(0, t)
    return ' '.join(lead + [text])

def embed(text):
    out = []
    for spec, tok, sess, names in parts:
        e = tok.encode(spec['documentPrefix'] + text)
        feed = {'input_ids': np.array([e.ids], dtype=np.int64), 'attention_mask': np.array([e.attention_mask], dtype=np.int64),
                'token_type_ids': np.zeros((1, len(e.ids)), dtype=np.int64)}
        v = sess.run([spec['output']], {k: x for k, x in feed.items() if k in names})[0][0]
        out.append(v / np.linalg.norm(v))
    j = P @ (np.concatenate(out) / np.sqrt(2))
    return j / np.linalg.norm(j)

rng = random.Random(5812)
same, shifted = [], []
for r in rng.sample(range(count - 1), n):
    v = embed(text_of(int(ids[r])))
    a, b = vecs[r].astype(np.float32), vecs[r + 1].astype(np.float32)
    same.append(float(a @ v / np.linalg.norm(a))); shifted.append(float(b @ v / np.linalg.norm(b)))
same = np.array(same)
print(f'{n} rows of the joint index: cosine to their own line again: min {same.min():.3f} p5 {np.percentile(same, 5):.3f} mean {same.mean():.3f}; to the next row\'s line: mean {np.mean(shifted):.3f}')

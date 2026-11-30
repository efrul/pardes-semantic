"""The published Daas-P256 query graph (Otzaria/otzaria-semantic-search, the release model-daas-p256-e4l8-v1, its files in build/outside-model/daas) beside our two int8 models, each embedding queries and
lines itself. Daas's cleaner and prefix are as its release's contract says; nothing of the release's code is run."""
import json, re, sqlite3, sys, unicodedata
from pathlib import Path
import numpy as np, onnxruntime as ort
from tokenizers import Tokenizer
sys.path.insert(0, '.')
from embed_corpus import strip_number
from pardes_semantic.clean import clean

def clean_daas(text):
    text = unicodedata.normalize('NFKC', re.sub(r'<[^>]+>', ' ', str(text or '')))
    return re.sub(r'\s+', ' ', re.sub('[֑-ׇ]', '', text)).strip().replace('״', '"').replace('׳', "'")

class Model:
    def __init__(self, folder, onnx, tokenizer, cleaner, qprefix='query: ', dprefix='', qmax=128, dmax=512, output='sentence_embedding', threads=4):
        folder = Path(folder)
        self.tq = Tokenizer.from_file(str(folder / tokenizer)); self.tq.no_padding(); self.tq.enable_truncation(qmax)
        self.td = Tokenizer.from_file(str(folder / tokenizer)); self.td.no_padding(); self.td.enable_truncation(dmax)
        o = ort.SessionOptions(); o.intra_op_num_threads = threads
        self.s = ort.InferenceSession(str(folder / onnx), sess_options=o, providers=['CPUExecutionProvider'])
        self.names = {i.name for i in self.s.get_inputs()}
        self.cleaner, self.qprefix, self.dprefix, self.output = cleaner, qprefix, dprefix, output
    def _run(self, tok, text):
        e = tok.encode(text)
        feed = {'input_ids': np.array([e.ids], dtype=np.int64), 'attention_mask': np.array([e.attention_mask], dtype=np.int64),
                'token_type_ids': np.zeros((1, len(e.ids)), dtype=np.int64)}
        v = self.s.run([self.output], {k: x for k, x in feed.items() if k in self.names})[0][0]
        return v / np.linalg.norm(v)
    def query(self, text): return self._run(self.tq, self.qprefix + self.cleaner(text))
    def doc(self, text): return self._run(self.td, self.dprefix + self.cleaner(text))

def models():
    return {'tune14': Model('build/model-joint5/a', 'model.int8.onnx', 'tokenizer.json', clean),
            'berel1': Model('build/model-joint5/b', 'model.int8.onnx', 'tokenizer.json', clean),
            'daas': Model('build/outside-model/daas', 'model.onnx', 'tokenizer.json', lambda t: clean_daas(clean(t)))}

class Lines:
    """A line's text as our index embeds it: short lines before it merged in, the number at its start taken off."""
    def __init__(self, db='build/library/seforim.db', merge=8, lead_max=3):
        self.con = sqlite3.connect(f'file:{db}?mode=ro', uri=True); self.merge, self.lead_max = merge, lead_max
    def text(self, line_id):
        book, index, content = self.con.execute('SELECT bookId, lineIndex, content FROM line WHERE id = ?', (line_id,)).fetchone()
        text = strip_number(clean(content)); lead = []
        for k in range(1, self.lead_max + 1):
            row = self.con.execute('SELECT content FROM line WHERE bookId = ? AND lineIndex = ?', (book, index - k)).fetchone()
            t = strip_number(clean(row[0] or '')) if row else ''
            if not t or len(t.split()) > self.merge: break
            lead.insert(0, t)
        return ' '.join(lead + [text])

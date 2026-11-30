#!/usr/bin/env python3
"""kbrag — 给你的知识库加「按意思找」。关键词 + 向量，混合检索，单文件、零必需依赖。
Hybrid keyword + vector retrieval over your own Q&A knowledge base. One file, no required deps.

  python kbrag.py build  examples/coffee_kb.csv            # 建向量索引（只需一次，改过的才重算）
  python kbrag.py search "机器嗡嗡响但是不出水" --kb examples/coffee_kb.csv
  python kbrag.py prompt "机器嗡嗡响但是不出水" --kb examples/coffee_kb.csv   # 生成可直接喂给任何大模型的提示词
  python kbrag.py eval   examples/questions.jsonl --kb examples/coffee_kb.csv  # 四种搜法打分

向量模型（--embedder 或环境变量 KBRAG_EMBEDDER）：
  ollama:bge-m3                本地，免费，数据不出电脑（默认）
  openai:text-embedding-3-small  任何 OpenAI 兼容接口；OPENAI_API_KEY / OPENAI_BASE_URL 从环境变量读
  hash                         不用模型的假向量，仅供测试/离线跑通，没有「懂意思」的能力
"""
import argparse
import csv
import hashlib
import heapq
import json
import math
import os
import re
import sys
import urllib.error
import urllib.request
from array import array
from pathlib import Path

try:
    import numpy as np
except ImportError:  # numpy 可选，没有就用纯 Python（几千条也只慢零点几秒）
    np = None

# ───────────────────────── 1. 读知识库 ─────────────────────────
# 一条知识 = 一块（chunk）。最少两列：title（问题/现象）、text（答案/做法）；可选 id、keywords（同义词，只给关键词搜索用）。


def load_docs(path):
    p = Path(path)
    if p.is_dir():
        files = sorted(x for x in p.rglob('*') if x.suffix.lower() in ('.csv', '.jsonl', '.json', '.md', '.markdown'))
        rows = [r for f in files for r in _read_one(f)]
    else:
        rows = _read_one(p)
    docs, seen = [], set()
    for i, d in enumerate(rows, 1):
        title, text = str(d.get('title') or '').strip(), str(d.get('text') or '').strip()
        if not (title or text):
            continue
        cid = str(d.get('id') or f'D{i:04d}')
        if cid in seen:
            raise ValueError(f'重复的 id：{cid}')
        seen.add(cid)
        docs.append({'id': cid, 'title': title, 'text': text, 'keywords': str(d.get('keywords') or '').strip()})
    return docs


def _read_one(p):
    ext = p.suffix.lower()
    if ext == '.csv':
        with open(p, encoding='utf-8-sig', newline='') as f:
            return list(csv.DictReader(f))
    if ext in ('.jsonl', '.json'):
        txt = p.read_text(encoding='utf-8').strip()
        if ext == '.json' or txt.startswith('['):
            return json.loads(txt)
        return [json.loads(x) for x in txt.splitlines() if x.strip()]
    # markdown：每个 # 标题开一块
    out, cur = [], None
    for line in p.read_text(encoding='utf-8').splitlines():
        if re.match(r'^#{1,6}\s', line):
            cur = {'title': re.sub(r'^#+\s*', '', line), 'text': ''}
            out.append(cur)
        elif cur is not None:
            cur['text'] += line + '\n'
    return out


def embed_text(d):
    """喂给向量模型的文本。注意：keywords（同义词堆）故意不放进来——一长串同义词会把意思搅浑，只给关键词搜索用。"""
    return f"{d['title']}\n{d['text']}".strip()


# ───────────────────────── 2. 关键词搜索（BM25） ─────────────────────────
_WORD = re.compile(r'[a-z0-9]+|[一-鿿]+')


def tokens(s):
    """英文按词；中文切相邻两字（「出水」「水泵」），不用分词库也能搜中文。"""
    out = []
    for m in _WORD.findall(s.lower()):
        if m.isascii():
            out.append(m)
        elif len(m) == 1:
            out.append(m)
        else:
            out += [m[i:i + 2] for i in range(len(m) - 1)]
    return out


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.tf, self.len, self.sets = [], [], []
        df = {}
        for d in docs:
            toks = tokens(f"{d['title']} {d['title']} {d['text']} {d['keywords']}")  # 标题权重 ×2
            c = {}
            for t in toks:
                c[t] = c.get(t, 0) + 1
            self.tf.append(c)
            self.sets.append(set(c))
            self.len.append(len(toks))
            for t in c:
                df[t] = df.get(t, 0) + 1
        n = len(docs)
        self.avg = (sum(self.len) / n) if n else 1
        self.idf = {t: math.log(1 + (n - v + 0.5) / (v + 0.5)) for t, v in df.items()}

    def search(self, query, k=10):
        """返回 ([(分数, 第几块)…], 覆盖率)。覆盖率 = 第一名命中了问题里多大比例的词，用来判断「关键词靠不靠谱」。"""
        q = list(dict.fromkeys(tokens(query)))
        scores = {}
        for t in q:
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i, c in enumerate(self.tf):
                f = c.get(t)
                if f:
                    scores[i] = scores.get(i, 0) + idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
        top = heapq.nlargest(k, ((s, -i) for i, s in scores.items()))
        hits = [(s, -ni) for s, ni in top]
        cover = (sum(1 for t in q if t in self.sets[hits[0][1]]) / len(q)) if hits and q else 0.0
        return hits, cover


# ───────────────────────── 3. 向量模型 ─────────────────────────
class EmbedError(Exception):
    pass


def _post(url, body, headers=None, timeout=60, proxy=True):
    req = urllib.request.Request(url, json.dumps(body).encode('utf-8'), {'Content-Type': 'application/json', **(headers or {})})
    opener = urllib.request.build_opener() if proxy else urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=timeout) as r:
            return json.loads(r.read().decode('utf-8'))
    except urllib.error.HTTPError as e:
        raise EmbedError(f'{e.code} {e.read().decode("utf-8", "replace")[:200]}')
    except (urllib.error.URLError, OSError) as e:
        raise EmbedError(f'连不上 {url}：{e}')


class Embedder:
    batch = 32

    def __init__(self, spec):
        self.spec = spec
        kind, _, model = spec.partition(':')
        self.kind, self.model = kind, model or {'ollama': 'bge-m3', 'openai': 'text-embedding-3-small'}.get(kind, '')
        if kind not in ('ollama', 'openai', 'hash'):
            raise ValueError(f'不认识的 embedder：{spec}（可选 ollama:<模型> / openai:<模型> / hash）')

    @property
    def name(self):
        return re.sub(r'[^\w.-]+', '_', f'{self.kind}-{self.model}' if self.model else self.kind)

    def embed(self, texts, timeout=60):
        out = []
        for i in range(0, len(texts), self.batch):
            out += self._batch(texts[i:i + self.batch], timeout)
        return out

    def _batch(self, texts, timeout):
        if self.kind == 'ollama':
            url = os.environ.get('OLLAMA_URL', 'http://127.0.0.1:11434').rstrip('/') + '/api/embed'
            r = _post(url, {'model': self.model, 'input': texts, 'keep_alive': '24h'}, timeout=timeout, proxy=False)
            return r['embeddings']
        if self.kind == 'openai':
            base = os.environ.get('OPENAI_BASE_URL', 'https://api.openai.com/v1').rstrip('/')
            key = os.environ.get('OPENAI_API_KEY', '')
            r = _post(base + '/embeddings', {'model': self.model, 'input': texts}, {'Authorization': f'Bearer {key}'}, timeout)
            return [x['embedding'] for x in sorted(r['data'], key=lambda x: x['index'])]
        return [self._hash(t) for t in texts]

    @staticmethod
    def _hash(t, dims=512):
        v = [0.0] * dims
        for tok in tokens(t):
            v[int(hashlib.sha1(tok.encode()).hexdigest()[:8], 16) % dims] += 1.0
        return v


def normalize(v):
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v] if n else [0.0] * len(v)


# ───────────────────────── 4. 向量索引（一个文件夹，三个文件） ─────────────────────────
# vectors.f32 = 每块一个向量首尾相连；rows.jsonl = 第几行是哪一块；meta.json = 模型、维度。
# 几千块不需要向量数据库：把问题向量和每块挨个做点积就行（numpy 几毫秒）。
class Store:
    def __init__(self, folder):
        folder = Path(folder)
        self.meta = json.loads((folder / 'meta.json').read_text(encoding='utf-8'))
        self.rows = [json.loads(x) for x in (folder / 'rows.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]
        d = self.dims = int(self.meta['dims'])
        raw = (folder / 'vectors.f32').read_bytes()
        if len(raw) != len(self.rows) * d * 4:
            raise ValueError('索引文件对不上，重新 build')
        a = array('f')
        a.frombytes(raw)
        self.mat = np.asarray(a, dtype='f4').reshape(len(self.rows), d) if np is not None else [a[i * d:(i + 1) * d] for i in range(len(self.rows))]

    def vector(self, i):
        return list(self.mat[i])

    def topk(self, q, k=5):
        q = normalize(q)
        if np is not None:
            s = self.mat @ np.asarray(q, dtype='f4')
            return [(float(s[i]), self.rows[i]['id']) for i in np.argsort(-s, kind='stable')[:k]]
        best = heapq.nlargest(k, ((sum(x * y for x, y in zip(v, q)), -i) for i, v in enumerate(self.mat)))
        return [(s, self.rows[-ni]['id']) for s, ni in best]


def index_dir(index, emb):
    return Path(index) / emb.name


def build(src, index, emb, log=print):
    """改过的块才重算（按内容 hash），所以每天跑都不费事。"""
    docs = load_docs(src)
    folder = index_dir(index, emb)
    old = {}
    if (folder / 'meta.json').exists():
        try:
            s = Store(folder)
            if s.meta.get('model') == emb.spec:
                old = {(r['id'], r['hash']): s.vector(i) for i, r in enumerate(s.rows)}
        except Exception:
            old = {}
    rows = [{'id': d['id'], 'hash': hashlib.sha1((emb.spec + embed_text(d)).encode()).hexdigest()[:16]} for d in docs]
    todo = [i for i, r in enumerate(rows) if (r['id'], r['hash']) not in old]
    new = emb.embed([embed_text(docs[i]) for i in todo]) if todo else []
    got = dict(zip(todo, new))
    vecs = [got[i] if i in got else old[(r['id'], r['hash'])] for i, r in enumerate(rows)]
    if not vecs:
        raise SystemExit('知识库是空的')
    folder.mkdir(parents=True, exist_ok=True)
    a = array('f')
    for v in vecs:
        a.extend(v)
    (folder / 'vectors.f32').write_bytes(a.tobytes())
    (folder / 'rows.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
    (folder / 'meta.json').write_text(json.dumps({'model': emb.spec, 'dims': len(vecs[0]), 'count': len(vecs)}), encoding='utf-8')
    log(f'索引 {len(vecs)} 块：复用 {len(vecs) - len(todo)}，新算 {len(todo)} → {folder}')
    return len(todo)


# ───────────────────────── 5. 合并 + 搜索 ─────────────────────────
def rrf(rankings, k=60):
    """RRF 倒数排名融合：每个名单里第 r 名得 1/(k+r) 分，各名单分数相加再排。
    关键词分数和向量相似度单位不同、不能直接加；名次谁都有，所以按名次合并。"""
    score = {}
    for ranking in rankings:
        for r, item in enumerate(ranking, 1):
            score[item] = score.get(item, 0.0) + 1.0 / (k + r)
    return sorted(score, key=lambda i: -score[i])


class KB:
    def __init__(self, src, index='index', embedder=None, vec_timeout=3):
        self.docs = load_docs(src)
        self.by_id = {d['id']: d for d in self.docs}
        self.bm25 = BM25(self.docs)
        self.emb = embedder or Embedder(os.environ.get('KBRAG_EMBEDDER', 'ollama:bge-m3'))
        self.vec_timeout = vec_timeout
        folder = index_dir(index, self.emb)
        try:
            self.store = Store(folder) if (folder / 'meta.json').exists() else None
        except Exception:
            self.store = None

    def keyword(self, q, k=10):
        hits, cover = self.bm25.search(q, k)
        return [self.docs[i]['id'] for _, i in hits], cover

    def vector(self, q, k=10):
        """向量搜。没有索引 / 模型挂了 / 超时 → 抛 EmbedError，由调用方降级成纯关键词。"""
        if self.store is None:
            raise EmbedError('还没建向量索引（先 python kbrag.py build ...）')
        qv = self.emb.embed([q], timeout=self.vec_timeout)[0]
        return [i for _, i in self.store.topk(qv, k)]

    def search(self, q, k=5, mode='fill', cover_ok=0.6, fill_n=3):
        """mode: keyword | vector | hybrid | fill
        fill（默认，线上在用的做法）：关键词的结果照常放前面，只在关键词没把握（覆盖率低或没结果）时，
        用向量「补位」几条，并标明是「按意思找到的」。关键词稳的时候不打扰；向量挂了照样能用。
        返回 {'results': [{id,title,text,how}], 'note': 降级说明}"""
        note = ''
        kw, cover = self.keyword(q, 30)
        if mode == 'keyword':
            ids, how = kw[:k], {}
        else:
            try:
                if mode == 'fill' and kw and cover >= cover_ok:
                    vids = []  # 关键词够稳，不调用向量模型
                else:
                    vids = self.vector(q, 30)
            except EmbedError as e:
                vids, note = [], f'向量不可用，已退回关键词：{e}'
            if mode == 'vector':
                ids = vids[:k]
            elif mode == 'hybrid':
                ids = rrf([kw, vids])[:k]
            else:  # fill
                ids = kw[:k]
                extra = [i for i in vids if i not in ids][:fill_n]
                ids = ids + extra
            how = {i: 'vector' for i in ids if i not in kw[:k]} if mode == 'fill' else {}
        out = [{'id': i, 'title': self.by_id[i]['title'], 'text': self.by_id[i]['text'], 'how': how.get(i, 'keyword' if mode != 'vector' else 'vector')} for i in ids]
        return {'results': out, 'note': note}


PROMPT = """你是客服/技术助手。只能依据下面【知识库】回答用户问题。
规则：
1. 知识库里没有答案或不确定时，直接说「知识库里没有找到」，并问一个能缩小范围的问题；不要编造。
2. 标了「按意思找到的」的条目不一定对口，使用前先判断是否真的匹配用户描述。
3. 回答末尾注明依据的条目编号。

【知识库】
{context}

【用户问题】
{question}
"""


def format_context(results):
    if not results:
        return '（没有找到相关条目）'
    parts = []
    for r in results:
        tag = ' · 按意思找到的，不一定对口' if r['how'] == 'vector' else ''
        parts.append(f"[{r['id']}{tag}] {r['title']}\n{r['text']}")
    return '\n\n'.join(parts)


# ───────────────────────── 6. 命令行 ─────────────────────────
def evaluate(kb, qfile, k=3):
    """考题格式：每行 {"q": "用户原话", "answer_ids": ["正确条目id", ...]}。前 k 条里命中任意一个正确答案算对。"""
    qs = [json.loads(x) for x in Path(qfile).read_text(encoding='utf-8').splitlines() if x.strip()]
    res = {}
    for mode in ('keyword', 'vector', 'hybrid', 'fill'):
        hit = 0
        for q in qs:
            ids = [r['id'] for r in kb.search(q['q'], k, mode)['results']]
            hit += bool(set(ids) & set(q['answer_ids']))
        res[mode] = hit
    print(f'共 {len(qs)} 题，前 {k} 条命中数：')
    for m, h in res.items():
        print(f'  {m:<8} {h:>3}  ({h / len(qs):.0%})')
    return res


def main(argv=None):
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    ap = argparse.ArgumentParser(description='关键词 + 向量 混合检索 / hybrid retrieval for your KB')
    ap.add_argument('cmd', choices=['build', 'search', 'prompt', 'eval'])
    ap.add_argument('arg', help='build: 知识库文件或目录 | search/prompt: 问题 | eval: 考题 jsonl')
    ap.add_argument('--kb', help='知识库文件或目录（search/prompt/eval 必填）')
    ap.add_argument('--index', default='index')
    ap.add_argument('--embedder', default=os.environ.get('KBRAG_EMBEDDER', 'ollama:bge-m3'))
    ap.add_argument('--mode', default='fill', choices=['keyword', 'vector', 'hybrid', 'fill'])
    ap.add_argument('-k', type=int, default=5)
    a = ap.parse_args(argv)
    emb = Embedder(a.embedder)
    if a.cmd == 'build':
        try:
            build(a.arg, a.index, emb)
        except EmbedError as e:
            sys.exit(f'向量模型出错：{e}\n  Ollama 用户：先 ollama pull {emb.model}，并确认 Ollama 在运行')
        return
    if not a.kb:
        sys.exit('需要 --kb 指定知识库')
    kb = KB(a.kb, a.index, emb)
    if a.cmd == 'eval':
        evaluate(kb, a.arg)
        return
    r = kb.search(a.arg, a.k, a.mode)
    if r['note']:
        print('⚠', r['note'])
    if a.cmd == 'prompt':
        print(PROMPT.format(context=format_context(r['results']), question=a.arg))
        return
    for n, x in enumerate(r['results'], 1):
        print(f"{n}. [{x['id']}] ({x['how']}) {x['title']}\n   {x['text'][:100]}")


if __name__ == '__main__':
    main()

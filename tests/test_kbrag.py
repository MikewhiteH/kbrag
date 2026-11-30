import sys, tempfile, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import kbrag

KB = Path(__file__).resolve().parent.parent / 'examples' / 'coffee_kb.csv'
# 假「懂意思」的模型：同一组近义词落在同一维度，用来离线验证流程（不是真模型）
CONCEPTS = [('嗡嗡', '不出水', '水泵', '流不出'), ('烧糊', '焦', '苦'), ('酸', '酸溜溜')]


class Fake(kbrag.Embedder):
    def __init__(self):
        super().__init__('hash')
        self.calls = 0
        self.down = False

    def _batch(self, texts, timeout):
        self.calls += 1
        if self.down:
            raise kbrag.EmbedError('down')
        out = []
        for t in texts:
            v = [0.0] * len(CONCEPTS)
            for i, grp in enumerate(CONCEPTS):
                v[i] = sum(w in t for w in grp)
            out.append(v if any(v) else [0.01] * len(CONCEPTS))
        return out


class T(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.emb = Fake()

    def test_tokens(self):
        self.assertEqual(kbrag.tokens('E01 出水'), ['e01', '出水'])
        self.assertEqual(kbrag.tokens('水泵空转'), ['水泵', '泵空', '空转'])

    def test_keyword(self):
        kb = kbrag.KB(KB, self.tmp, self.emb)
        ids, cover = kb.keyword('E01 是什么意思')
        self.assertEqual(ids[0], 'K007')

    def test_rrf(self):
        self.assertEqual(kbrag.rrf([['a', 'b'], ['b', 'c']])[0], 'b')

    def test_build_incremental(self):
        self.assertEqual(kbrag.build(KB, self.tmp, self.emb, log=lambda *_: None), 16)
        self.assertEqual(kbrag.build(KB, self.tmp, self.emb, log=lambda *_: None), 0)  # 没改动：全部复用

    def test_fill_adds_vector_hits_when_keyword_weak(self):
        kbrag.build(KB, self.tmp, self.emb, log=lambda *_: None)
        kb = kbrag.KB(KB, self.tmp, self.emb)
        r = kb.search('机器一直嗡嗡响 流不出来', 5, 'fill')['results']
        self.assertIn('K001', [x['id'] for x in r])
        self.assertTrue(any(x['how'] == 'vector' for x in r))

    def test_fill_skips_vector_when_keyword_confident(self):
        kbrag.build(KB, self.tmp, self.emb, log=lambda *_: None)
        kb = kbrag.KB(KB, self.tmp, self.emb)
        before = self.emb.calls
        r = kb.search('E01', 5, 'fill')['results']
        self.assertEqual(r[0]['id'], 'K007')
        self.assertEqual(self.emb.calls, before)  # 关键词稳 → 不调用模型

    def test_model_down_falls_back_to_keyword(self):
        kbrag.build(KB, self.tmp, self.emb, log=lambda *_: None)
        kb = kbrag.KB(KB, self.tmp, self.emb)
        self.emb.down = True
        r = kb.search('嗡嗡响 流不出来', 5, 'fill')
        self.assertIn('退回关键词', r['note'])

    def test_no_index_falls_back(self):
        kb = kbrag.KB(KB, self.tmp, self.emb)  # 没 build
        self.assertIn('退回关键词', kb.search('嗡嗡响', 5, 'fill')['note'])

    def test_markdown_and_duplicate_id(self):
        p = Path(self.tmp) / 'a.md'
        p.write_text('# 问题一\n答案一\n# 问题二\n答案二\n', encoding='utf-8')
        self.assertEqual([d['title'] for d in kbrag.load_docs(p)], ['问题一', '问题二'])
        c = Path(self.tmp) / 'b.csv'
        c.write_text('id,title,text\nX,a,b\nX,c,d\n', encoding='utf-8')
        with self.assertRaises(ValueError):
            kbrag.load_docs(c)


if __name__ == '__main__':
    unittest.main()

# kbrag — 让大模型「按意思」查你的知识库，少编造

单文件（`kbrag.py`）、零必需依赖、几千条知识够用。关键词 + 向量混合检索，向量模型可以是**本地免费**的（Ollama + bge-m3），也可以是任何 OpenAI 兼容接口。

*One file, no required deps. Hybrid keyword + vector retrieval for grounding LLM answers in your own knowledge base — local embedding model or any OpenAI-compatible API.*

## 它解决什么问题

接大模型 API 回答业务问题，常见两个坑：

1. **模型不知道你公司的事 → 编**（幻觉）。解法：先从你的知识库找出相关条目，贴给模型，让它**只依据这些回答**（RAG）。
2. **用户的说法和知识库写法不一样 → 搜不到**。知识库写「水泵空转」，用户说「机器嗡嗡响但不出水」，关键词一个字都对不上。解法：加一路**按意思找**（向量）。

## 原理（打个比方）

- **关键词搜索** = 按书名有没有这几个字找书。快、准，但只认字。
- **向量搜索** = 懂行的图书管理员。你说「嗡嗡响不出水」，他把写着「水泵空转」的那本也拿来。做法：模型把每条知识变成一串数字（一个点），意思越近点越近；用户的问题也变成一个点，找最近的几个。
- **向量模型只管「找哪几条」**，真正交给大模型的还是你知识库里的**原文**——所以答案有出处，模型不用靠猜。

```
建一次：知识库 ──每条变成向量──▶ index/（存盘，改过的才重算）
每次查：问题 ─┬─▶ 关键词(BM25) ──┐
              └─▶ 向量（问题也变成点，找最近的）──┴─▶ 合并 ─▶ 原文条目 ─▶ 塞进提示词 ─▶ 大模型
```

## 四个实战经验（都写进了代码）

1. **关键词有把握就别打扰，没把握再「补位」**（`--mode fill`，默认）：关键词覆盖了问题里大部分词 → 直接用，不调用向量模型；覆盖率低或没结果 → 关键词结果照常放前面，向量补几条，标明「按意思找到的，不一定对口」。比一上来就混合更稳，也更省。
2. **别把同义词堆喂给向量模型**：`keywords` 列只给关键词搜索用。一长串同义词放进向量文本会把意思搅浑。
3. **向量挂了就退回关键词**：模型没开、超时（默认 3 秒）、没建索引，都只是降级，不会报错中断。
4. **先做考题再上线**：`eval` 用你自己的真实提问，对比 keyword / vector / hybrid / fill 四种搜法的命中数，别凭感觉选。

## 5 分钟跑起来

```bash
# 1) 装本地向量模型（免费、数据不出电脑）：https://ollama.com
ollama pull bge-m3

# 2) 建索引（只需一次；以后改了知识库再跑，只重算改过的）
python kbrag.py build examples/coffee_kb.csv

# 3) 搜
python kbrag.py search "机器一直嗡嗡响，流不出水" --kb examples/coffee_kb.csv

# 4) 生成可以直接丢给任何大模型的提示词（里面已经带上检索到的原文）
python kbrag.py prompt "机器一直嗡嗡响，流不出水" --kb examples/coffee_kb.csv

# 5) 用自己的考题打分
python kbrag.py eval examples/questions.jsonl --kb examples/coffee_kb.csv
```

不想装 Ollama？用云端接口：

```bash
export OPENAI_API_KEY=...            # 只从环境变量读，别写进代码
export OPENAI_BASE_URL=https://api.openai.com/v1   # 或任何兼容接口
export KBRAG_EMBEDDER=openai:text-embedding-3-small
```

没有任何向量模型也能跑（只有关键词）：搜索时自动降级；`--embedder hash` 是不懂意思的假向量，只用来测试。

## 你的知识库长什么样

CSV / JSONL / Markdown / 一个文件夹都行。每条一块，最少两列：

| 列 | 必填 | 说明 |
|---|---|---|
| `title` | ✓ | 问题或现象，写成用户会说的样子 |
| `text` | ✓ | 答案或做法 |
| `id` | | 不填自动编号 |
| `keywords` | | 同义词、错误码、英文说法——只给关键词搜索用 |

Markdown 里每个 `#` 标题自动成一块。

## 接到你的大模型 API

```python
from kbrag import KB, PROMPT, format_context

kb = KB('my_kb.csv')                          # 先 python kbrag.py build my_kb.csv
hits = kb.search(user_question, k=5)          # {'results': [...], 'note': ''}
prompt = PROMPT.format(context=format_context(hits['results']), question=user_question)
answer = call_your_llm(prompt)                # 任何模型、任何 SDK
```

`PROMPT` 里的规则：只依据知识库回答；没有就说没有并追问一句；标了「按意思找到的」的先自己判断对不对口；末尾注明条目编号。想要更严，改这段话就行。

## 文件

- `kbrag.py` 全部代码（读库 → 关键词 → 向量 → 合并 → 命令行）
- `examples/` 示例知识库（虚构的咖啡机售后）和示例考题
- `tests/` 离线测试（不联网、不需要真模型）：`python -m unittest discover -s tests`

## 局限

- 几千到几万条以内够用（挨个算点积）；再大请换向量数据库。
- 中文关键词用「相邻两字」切，没用分词库——够用，但不如专业分词精细。
- 向量只是「更会找」，不保证对：知识库里没有的内容，模型还是应该说不知道（提示词里已要求）。

MIT License

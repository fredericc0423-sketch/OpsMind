"""Runbook 页级离线评测。读取历史索引的文本列，绝不写入 Chroma。"""
import math
import re
import sqlite3
import time
from pathlib import Path
from collections import Counter, defaultdict
from statistics import mean, median
from .data import write_csv

def terms(text):
    # 这套题为英文，沿用项目的技术英文分词模式。中文需另接 Jieba。
    return re.findall(r'[a-z0-9]+(?:[._:/-][a-z0-9]+)*', text.lower())


def read_chunks(path):
    path = Path(path).resolve(strict=True)
    if path.is_dir():
        path /= 'chroma.sqlite3'
    conn = sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)
    try:
        conn.execute('PRAGMA query_only=ON')
        sql = """
        SELECT a.string_value, b.string_value FROM embedding_metadata a
        JOIN embedding_metadata b ON a.id=b.id
        JOIN embeddings e ON a.id=e.id JOIN segments s ON e.segment_id=s.id
        JOIN collections c ON c.id=s.collection
        WHERE a.key='section' AND b.key='chroma:document' AND c.name=?
        ORDER BY a.id
        """
        result = []
        for section, body in conn.execute(sql, ('opsmind_runbooks',)):
            title, _, url = section.rpartition(' | ')
            if not url.startswith('http'):
                raise ValueError('缺少来源 URL，请使用完整知识库，不能使用三篇演示文档')
            result.append((url.strip(), title, body))
        if not result:
            raise ValueError('找不到 opsmind_runbooks 的文本片段')
        return result
    finally:
        conn.close()


class BM25:
    """小型倒排表。k1=1.5, b=0.75，负 IDF 采用平均值的 1/4。"""
    def __init__(self, documents):
        self.post = defaultdict(list)
        lengths = []
        for i, text in enumerate(documents):
            tokens = terms(text)
            lengths.append(len(tokens))
            for token, freq in Counter(tokens).items():
                self.post[token].append((i, freq))
        n = len(lengths)
        if not self.post:
            raise ValueError('英文词表为空')
        avg = mean(lengths)
        self.norm = [1.5 * (0.25 + 0.75 * length / avg) for length in lengths]
        idf = {w: math.log((n-len(v)+0.5)/(len(v)+0.5)) for w,v in self.post.items()}
        floor = 0.25 * mean(idf.values())
        self.idf = {w: floor if val < 0 else val for w,val in idf.items()}

    def score(self, query):
        scores = defaultdict(float)
        for token in terms(query):
            for i, freq in self.post.get(token, ()):
                scores[i] += self.idf[token] * 2.5 * freq / (freq + self.norm[i])
        return scores


def distinct_pages(ranking):
    return list(dict.fromkeys(ranking))


class PageSearch:
    """保留正文召回，给标题匹配额外权重，按 URL 保留最高分片段。"""
    def __init__(self, chunks):
        self.chunks = chunks
        self.body = BM25([c[2] for c in chunks])
        self.pages = list(dict.fromkeys(c[0] for c in chunks))
        self.titles = BM25(list({url: title for url,title,_ in chunks}.values()))
        self.substantive = [not ('License URL:' in body and 'Attribution:' in body)
                            for _,_,body in chunks]

    def search(self, query, method="body", with_text=False):
        scores = self.body.score(query)
        bonus = {}
        if method != 'body':
            # 只提升已有正文匹配的页，不引入没有正文证据的页面。
            bonus = {self.pages[j]: s for j,s in self.titles.score(query).items()}
        def weight(i):
            return scores[i] + 2.0 * bonus.get(self.chunks[i][0], 0)
        ix = [i for i in scores if method != 'body_title' or self.substantive[i]]
        if method == 'guarded':
            # 只调前五页内部顺序，不丢失原有 Top-5 中的任何一个来源。
            base = sorted(ix, key=lambda i: (-scores[i],i))
            pool = set(distinct_pages(self.chunks[i][0] for i in base)[:5])
            ix = [i for i in ix if self.chunks[i][0] in pool]
        ranked = sorted(ix, key=lambda i: (-weight(i), i))
        selected = {}
        for i in ranked:
            url,title,body = self.chunks[i]
            if url not in selected:
                selected[url] = i
        if with_text:
            # 仅用于本地查看，不把原始资料写入报告。
            return [self.chunks[i] for i in list(selected.values())[:5]]
        return list(selected)[:5]


def measures(ranking, relevant, k=5):
    gold = set(relevant)
    if not gold or k < 1:
        raise ValueError('相关页面不能为空，k 必须为正数')
    seen, hits = set(), []
    for i, url in enumerate(ranking[:k], 1):
        if url in gold and url not in seen:
            hits.append(i)
        seen.add(url)
    dcg = sum(1 / math.log2(i+1) for i in hits)
    ideal = sum(1 / math.log2(i+1) for i in range(1, min(k, len(gold))+1))
    return {'recall':len(hits)/len(gold),'precision':len(hits)/k,
            'mrr': 1/hits[0] if hits else 0, 'ndcg':dcg/ideal}


def experiment(chunks, questions):
    model = PageSearch(chunks)
    missing = {u for q in questions for u in q['relevant']} - set(model.pages)
    if missing:
        raise ValueError('参考页不在索引中，请先检查语料版本或 URL：'+str(sorted(missing)))
    records = []
    for q in questions:
        for method in ('body','body_title','guarded'):
            # 先预热，再记录三次查询中位数，不计索引建立耗时。
            rank = model.search(q['query'], method)
            lat = []
            for _ in range(3):
                start = time.perf_counter()
                model.search(q['query'], method)
                lat.append(1000 * (time.perf_counter()-start))
            records.append(dict(id=q['id'], method=method,
                                urls=rank, ms=round(median(lat),3)))
    return {'chunks':len(chunks), 'pages':len(model.pages), 'records':records}


def summarize(questions, result, out):
    byid = {q['id']:q for q in questions}
    if len(byid) != len(questions):
        raise ValueError('问题 ID 重复')
    details, buckets = [], defaultdict(list)
    seen = set()
    for record in result['records']:
        ident, mode = record['id'], record['method']
        if (mode,ident) in seen:
            raise ValueError('重复的检索结果')
        seen.add((mode,ident))
        q = byid[ident]
        for k in (2,5):
            v = measures(record['urls'][:k], q['relevant'], k)
            item = dict(split=q['split'],method=mode,k=k,id=ident,**v,ms=record['ms'],
                        query=q['query'],gold=' | '.join(q['relevant']),
                        actual=' | '.join(record['urls'][:k]))
            buckets[q['split'],mode,k].append(item)
            details.append(item)
    report = []
    for (split,mode,k), rows in sorted(buckets.items()):
        if len(rows) != sum(q['split']==split for q in questions):
            raise ValueError('检索题目和结果数量不匹配')
        avg = {m:round(mean(i[m] for i in rows),6) for m in ['recall','precision','mrr','ndcg']}
        times = sorted(i['ms'] for i in rows)
        report.append(dict(split=split,method=mode,k=k,n=len(rows),**avg,
                           median_ms=round(median(times),3),p95_ms=times[math.ceil(len(times)*.95)-1]))
    write_csv(out/'retrieval.csv',report)
    write_csv(out/'retrieval_queries.csv',details)
    return report

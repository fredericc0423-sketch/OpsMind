import re
import os
import jieba

from functools import lru_cache

from rank_bm25 import BM25Okapi
from langchain_core.documents import Document

from app.rag_store import RUNBOOK_PATH
from app.runbook_loader import load_runbook_chunks


def tokenize(text: str) -> list[str]:

    text = text.lower()

    parts = re.findall(
        r"[a-z0-9]+(?:[._:/-][a-z0-9]+)*|[\u4e00-\u9fff]+",
        text
    )

    tokens = []

    for part in parts:

        if part.isascii():
            tokens.append(part)

        else:
            tokens.extend(
                jieba.lcut(part)
            )

    return tokens


@lru_cache(maxsize=1)
def build_bm25_index(version):

    documents = load_runbook_chunks()

    if not documents:
        raise ValueError("BM25 知识库为空")

    tokenized_corpus = [
        tokenize(document.page_content)
        for document in documents
    ]

    bm25 = BM25Okapi(tokenized_corpus)

    return bm25, documents, tokenized_corpus


@lru_cache(maxsize=1)
def build_page_index(version):
    from opsmind_eval.retrieval import PageSearch
    chunks = []
    for doc in load_runbook_chunks():
        section = doc.metadata.get("section", "")
        title, sep, url = section.rpartition(" | ")
        if not sep or not url.startswith("http"):
            raise ValueError("页级重排需要含来源 URL 的完整 runbooks.md")
        chunks.append((url.strip(), title, doc.page_content))
    return PageSearch(chunks)


def search_bm25(
    query: str,
    k: int = 2
) -> list[Document]:

    if k <= 0:
        return []

    query_tokens = tokenize(query)

    if not query_tokens:
        return []

    stat = RUNBOOK_PATH.stat()

    version = (
        stat.st_mtime_ns,
        stat.st_size
    )

    # 显式开关。限英文、候选数不超过 5，其余走原 BM25。
    if os.getenv("OPSMIND_PAGE_BM25") == "1" and query.isascii() and k <= 5:
        hits = build_page_index(version).search(query, "guarded", with_text=True)
        return [
            Document(page_content=body, metadata={
                "source": "runbooks.md", "section": f"{title} | {url}"
            }) for url, title, body in hits[:k]
        ]

    bm25, documents, corpus = build_bm25_index(
        version
    )

    scores = bm25.get_scores(query_tokens)

    query_set = set(query_tokens)

    candidates = [
        i
        for i, tokens in enumerate(corpus)
        if query_set.intersection(tokens)
    ]

    ranked_indices = sorted(
        candidates,
        key=lambda i: scores[i],
        reverse=True
    )[:k]

    results = [
        documents[i]
        for i in ranked_indices
    ]

    return results
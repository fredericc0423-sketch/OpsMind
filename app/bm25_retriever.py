import re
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
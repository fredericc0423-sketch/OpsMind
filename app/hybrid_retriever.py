from collections import defaultdict

from langchain_core.documents import Document

from app.bm25_retriever import search_bm25
from app.rag_store import get_vector_store


def get_document_key(document: Document):

    return (
        document.metadata.get("source", ""),
        document.metadata.get("section", ""),
        document.page_content
    )


def reciprocal_rank_fusion(
    rankings: list[list[Document]],
    k: int = 2,
    constant: int = 60
) -> list[Document]:

    if constant <= 0:
        raise ValueError("constant 必须大于 0")

    if k <= 0:
        return []

    scores = defaultdict(float)

    documents = {}

    for ranking in rankings:

        seen = set()

        for rank, document in enumerate(
            ranking,
            start=1
        ):

            key = get_document_key(document)

            if key in seen:
                continue

            seen.add(key)

            scores[key] += 1 / (constant + rank)

            documents[key] = document

    ranked_keys = sorted(
        scores,
        key=lambda key: scores[key],
        reverse=True
    )

    return [
        documents[key]
        for key in ranked_keys[:k]
    ]


def search_hybrid(
    query: str,
    k: int = 2,
    candidate_k: int = 5
) -> list[Document]:

    if k <= 0 or not query.strip():
        return []

    candidate_k = max(k, candidate_k)

    # 1. BM25 关键词检索
    bm25_results = search_bm25(
        query=query,
        k=candidate_k
    )

    # 2. Chroma 向量检索
    vector_store = get_vector_store()

    dense_results = vector_store.similarity_search(
        query=query,
        k=candidate_k
    )

    # 3. RRF 融合
    results = reciprocal_rank_fusion(
        rankings=[
            bm25_results,
            dense_results
        ],
        k=k,
        constant=60
    )

    return results
import os

from app.rag_store import get_vector_store
from app.hybrid_retriever import search_hybrid
from app.reranker import rerank_documents


def resolve_retrieval_mode():
    mode = os.getenv("OPSMIND_RETRIEVAL_MODE")
    if mode is None:
        mode = (
            "rerank"
            if os.getenv("ENABLE_RERANKER", "0") == "1"
            else "hybrid"
        )
    if mode not in {"dense", "hybrid", "rerank"}:
        raise ValueError(f"Unknown retrieval mode: {mode}")
    return mode


def retrieve_runbooks(query, k=2):
    if k <= 0 or not query.strip():
        return []

    mode = resolve_retrieval_mode()
    print("Retrieval mode:", mode)

    # B组：纯向量检索

    if mode == "dense":

        return get_vector_store().similarity_search(
            query=query,
            k=k
        )

    # C组：混合检索

    if mode == "hybrid":

        return search_hybrid(
            query=query,
            k=k,
            candidate_k=max(5, k)
        )

    # D组：混合检索 + 重排序

    if mode == "rerank":

        candidates = search_hybrid(
            query=query,
            k=max(5, k),
            candidate_k=max(5, k)
        )

        return rerank_documents(
            query=query,
            documents=candidates,
            k=k
        )

    raise ValueError(f"Unknown retrieval mode: {mode}")
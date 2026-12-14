import os

from functools import lru_cache
from langchain_core.documents import Document


MODEL_NAME = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"


@lru_cache(maxsize=1)
def get_reranker():

    from sentence_transformers import CrossEncoder

    model = CrossEncoder(
        MODEL_NAME,
        device=os.getenv("RERANKER_DEVICE", "cpu"),
        max_length=512
    )

    return model


def rerank_documents(
    query: str,
    documents: list[Document],
    k: int = 2
) -> list[Document]:

    if not documents or k <= 0 or not query.strip():
        return []

    model = get_reranker()

    pairs = [
        (query, document.page_content)
        for document in documents
    ]

    scores = model.predict(
        pairs,
        batch_size=8,
        show_progress_bar=False
    )

    scored_documents = list(zip(documents, scores))

    scored_documents.sort(
        key=lambda item: float(item[1]),
        reverse=True
    )

    return [
        document
        for document, score
        in scored_documents[:k]
    ]
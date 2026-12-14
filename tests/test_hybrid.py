from langchain_core.documents import Document

from app.hybrid_retriever import reciprocal_rank_fusion


def test_rrf():

    a = Document(page_content="A")
    b = Document(page_content="B")
    c = Document(page_content="C")

    results = reciprocal_rank_fusion(
        rankings=[
            [a, b],
            [b, c]
        ],
        k=2
    )

    assert [
        doc.page_content
        for doc in results
    ] == ["B", "A"]


def test_rrf_duplicate():

    a = Document(page_content="A")
    b = Document(page_content="B")

    results = reciprocal_rank_fusion(
        rankings=[
            [a, a],
            [b, a]
        ],
        k=2
    )

    assert len(results) == 2

    assert results[0].page_content == "A"


def test_rrf_empty():

    results = reciprocal_rank_fusion(
        rankings=[[], []],
        k=2
    )

    assert results == []
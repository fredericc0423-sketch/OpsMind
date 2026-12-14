from app.rag_store import get_vector_store

from app.runbook_loader import (
    load_runbook_documents,
    load_runbook_chunks
)


def build_index():

    documents = load_runbook_documents()

    chunks = load_runbook_chunks()

    if not chunks:
        raise ValueError("知识库为空，无法建立索引")

    vector_store = get_vector_store()

    old_ids = vector_store.get()["ids"]

    if old_ids:
        vector_store.delete(ids=old_ids)

    batch_size = 16
    total = len(chunks)

    print("Total chunks:", total)
    print("Batch size:", batch_size)

    for start in range(0, total, batch_size):

        batch = chunks[start:start + batch_size]

        vector_store.add_documents(batch)

        completed = min(start + batch_size, total)

        print(
            f"Indexed: {completed}/{total} "
            f"({completed / total * 100:.2f}%)",
            flush=True
        )

    print("知识库索引构建成功！")
    print("文档数量:", len(documents))
    print("Chunk 数量:", len(chunks))


if __name__ == "__main__":
    build_index()
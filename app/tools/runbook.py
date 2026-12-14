from langchain_core.tools import tool

from app.rag_store import CHROMA_DIR
from app.retrieval_pipeline import (
    retrieve_runbooks,
    resolve_retrieval_mode,
)


@tool
def search_runbook(query: str) -> str:
    """Search operational runbooks for diagnostic guidance, not incident observations."""
    if not CHROMA_DIR.is_dir():
        raise RuntimeError("Runbook index unavailable. Run build_index.py first.")

    mode = resolve_retrieval_mode()
    results = retrieve_runbooks(query=query, k=2)

    output = [
        f"Retrieval mode: {mode}",
        "General runbook guidance, not evidence about this incident."
    ]

    if not results:
        output.append("No relevant runbook chunks found.")
        return "\n".join(output)

    for document in results:
        source = document.metadata.get("source", "unknown")
        section = document.metadata.get("section", "unknown")
        output.append(
            f"Source: {source}\n"
            f"Section: {section}\n"
            f"Content: {document.page_content}"
        )

    return "\n\n".join(output)

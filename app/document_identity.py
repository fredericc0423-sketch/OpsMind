import json
import hashlib

from langchain_core.documents import Document


def get_chunk_id(document: Document) -> str:

    payload = [
        document.metadata.get("source", ""),
        document.metadata.get("section", ""),
        document.page_content
    ]

    text = json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":")
    )

    encoded = text.encode("utf-8")

    chunk_id = hashlib.sha256(
        encoded
    ).hexdigest()

    return chunk_id
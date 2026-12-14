import re

from langchain_core.documents import Document
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)

from app.rag_store import RUNBOOK_PATH


def load_runbook_documents() -> list[Document]:

    text = RUNBOOK_PATH.read_text(encoding="utf-8")

    sections = re.split(r"(?m)^---[ \t]*$", text)

    documents = []

    for section in sections:

        section = section.strip()

        if not section:
            continue

        title = section.splitlines()[0].lstrip("# ").strip()

        document = Document(
            page_content=section,
            metadata={
                "source": "runbooks.md",
                "section": title
            }
        )

        documents.append(document)

    return documents


def load_runbook_chunks() -> list[Document]:

    documents = load_runbook_documents()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=400,
        chunk_overlap=50
    )

    chunks = splitter.split_documents(documents)

    return chunks
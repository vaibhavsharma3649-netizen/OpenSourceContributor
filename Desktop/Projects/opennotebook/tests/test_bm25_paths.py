from langchain_core.documents import Document

from Backend.ingestion import _bm25_documents


def test_bm25_document_starts_with_source_path():
    chunks = [Document(page_content="def main(): pass", metadata={"source": "src/app/main.py"})]
    out = _bm25_documents(chunks)
    assert out[0].page_content == "src/app/main.py\ndef main(): pass"
    assert out[0].metadata == chunks[0].metadata


def test_bm25_documents_handle_missing_source():
    chunks = [Document(page_content="x", metadata={})]
    out = _bm25_documents(chunks)
    assert out[0].page_content == "\nx"

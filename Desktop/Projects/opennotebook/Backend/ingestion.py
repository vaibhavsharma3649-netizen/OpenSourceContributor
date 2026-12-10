"""
GitHub repo ingestion → chunked documents in Chroma + BM25.

Fixes from code review:
- Catches UnicodeDecodeError (not AssertionError)
- Skips binary files by extension
- Skips files > 1 MB
- Checks tree.truncated
- BM25 built from chunks (not whole documents)
- Chroma collection scoped per repo; skips if already indexed
"""
import os
from pathlib import PurePosixPath

from github import Github, Auth
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever

from .config import (
    GITHUB_TOKEN,
    CHROMA_DIR,
    EMBEDDING_MODEL,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    BINARY_EXTENSIONS,
    MAX_FILE_SIZE_BYTES,
)

# ── Shared singletons ─────────────────────────────────────────────
_github_client: Github | None = None
_embd_model: HuggingFaceEmbeddings | None = None


def get_github() -> Github:
    global _github_client
    if _github_client is None:
        _github_client = Github(auth=Auth.Token(GITHUB_TOKEN))
    return _github_client


def get_embedding_model() -> HuggingFaceEmbeddings:
    global _embd_model
    if _embd_model is None:
        _embd_model = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    return _embd_model


def _owner_repo_from_url(url: str) -> str:
    """Extract 'owner/repo' from a GitHub URL."""
    parts = url.rstrip("/").split("/")
    return f"{parts[-2]}/{parts[-1]}"


def _collection_name(owner_repo: str) -> str:
    return "repo_" + owner_repo.replace("/", "_").replace("-", "_")


def _is_binary(path: str) -> bool:
    return PurePosixPath(path).suffix.lower() in BINARY_EXTENSIONS


def _bm25_documents(chunks: list[Document]) -> list[Document]:
    """Copy chunks with the source path prefixed so file-path queries hit BM25."""
    return [
        Document(
            page_content=f"{doc.metadata.get('source', '')}\n{doc.page_content}",
            metadata=doc.metadata,
        )
        for doc in chunks
    ]


# ── Ingestion ──────────────────────────────────────────────────────

def ingest_repo(repo_url: str) -> dict:
    """
    Fetch all text files from a GitHub repo, chunk them,
    store in Chroma, and build a hybrid retriever.

    Returns a dict with the retriever and metadata.
    """
    owner_repo = _owner_repo_from_url(repo_url)
    g = get_github()
    repo = g.get_repo(owner_repo)

    col_name = _collection_name(owner_repo)
    embd = get_embedding_model()

    # ── Check if already indexed ──────────────────────────────────
    code_store = Chroma(
        collection_name=col_name,
        embedding_function=embd,
        persist_directory=CHROMA_DIR,
    )
    existing = code_store._collection.count()

    if existing > 0:
        # Already indexed — just rebuild BM25 from stored docs
        all_docs = code_store.get()
        chunks = [
            Document(page_content=text, metadata=meta)
            for text, meta in zip(all_docs["documents"], all_docs["metadatas"])
        ]
    else:
        # ── Fetch files ───────────────────────────────────────────
        tree = repo.get_git_tree("HEAD", recursive=True)
        if tree.truncated:
            print(f"⚠️  Tree for {owner_repo} is truncated; some files may be missing.")

        documents: list[Document] = []
        for item in tree.tree:
            if item.type != "blob":
                continue
            if _is_binary(item.path):
                continue
            if item.size and item.size > MAX_FILE_SIZE_BYTES:
                continue
            try:
                fc = repo.get_contents(item.path)
                raw = fc.decoded_content.decode("utf-8")
                documents.append(
                    Document(page_content=raw, metadata={"source": item.path})
                )
            except UnicodeDecodeError:
                continue
            except Exception as exc:
                print(f"Skipping {item.path}: {exc}")
                continue

        # ── Chunk ─────────────────────────────────────────────────
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
        )
        chunks = splitter.split_documents(documents)

        # ── Store with deterministic IDs (no duplicates) ──────────
        ids = [f"{doc.metadata['source']}::{i}" for i, doc in enumerate(chunks)]
        code_store.add_documents(chunks, ids=ids)

    # ── Build hybrid retriever ────────────────────────────────────
    bm25 = BM25Retriever.from_documents(_bm25_documents(chunks))
    bm25.k = 8
    vector_retriever = code_store.as_retriever(search_kwargs={"k": 6})
    hybrid = EnsembleRetriever(
        retrievers=[bm25, vector_retriever], weights=[0.4, 0.6]
    )

    return {
        "owner_repo": owner_repo,
        "repo": repo,
        "retriever": hybrid,
        "chunk_count": len(chunks),
    }

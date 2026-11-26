"""
Central configuration — reads .env once, exposes typed settings.
"""
import os
from dotenv import load_dotenv

load_dotenv()

GITHUB_TOKEN: str = os.getenv("GITHUB_TOKEN", "")
NVIDIA_API_KEY: str = os.getenv("NVIDIA_API_KEY", "")

# Chroma
CHROMA_DIR = os.path.join(os.path.dirname(__file__), "..", "chroma_store")

# Embedding model
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# LLM
LLM_MODEL = "nvidia/nemotron-3.5-bolt-e4b"

# Chunking
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150

# Binary extensions to skip during repo ingestion
BINARY_EXTENSIONS = frozenset({
    ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".ico", ".svg", ".webp",
    ".woff", ".woff2", ".ttf", ".eot", ".otf",
    ".pdf", ".zip", ".tar", ".gz", ".bz2", ".7z", ".rar",
    ".exe", ".dll", ".so", ".dylib", ".pyc", ".pyo",
    ".mp3", ".mp4", ".avi", ".mov", ".wav", ".flac",
    ".lock", ".bin", ".dat", ".db", ".sqlite",
})

MAX_FILE_SIZE_BYTES = 1_000_000  # 1 MB

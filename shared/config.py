"""Shared configuration for StoriesOfFribourg pipelines."""
from pathlib import Path

# Project root
PROJECT_ROOT = Path(__file__).parent.parent

# Data directories (gitignored)
DATA_DIR = PROJECT_ROOT / "data"
IMAGES_DIR = DATA_DIR / "images"
RAW_TEXT_DIR = DATA_DIR / "raw_text"
CHAPTERS_DIR = DATA_DIR / "chapters"
CHUNKS_DIR = DATA_DIR / "chunks"
EMBEDDINGS_DIR = DATA_DIR / "embeddings"
COMBINED_TEXT = DATA_DIR / "combined.txt"

# OCR settings
OCR_MODEL = "qwen2.5vl:3b"
OCR_WORKER_PORTS = [11435, 11436, 11437]
OCR_MAX_IMAGE_DIM = 1600
OCR_REQUEST_TIMEOUT = 600
OCR_MAX_RETRIES = 5

# Phase 1/2 (llama-cpp-python) settings
LLAMA_MODEL_PATH = "/usr/share/ollama/.ollama/models/blobs/sha256-e9758e589d443f653821b7be9bb9092c1bf7434522b70ec6e83591b1320fdb4d"
PHASE1_BATCH_SIZE = 4

# RAG settings
PGVECTOR_CONN = "postgresql://postgres:postgres@localhost:5555/rag_db"
EMBED_MODEL = "qwen3-embedding:4b"
CHAT_MODEL = "qwen3-raised-context-9b:latest"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
TOP_K = 4

# Ensure directories exist
for d in [IMAGES_DIR, RAW_TEXT_DIR, CHAPTERS_DIR, CHUNKS_DIR, EMBEDDINGS_DIR]:
    d.mkdir(parents=True, exist_ok=True)
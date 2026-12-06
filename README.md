# Stories of Fribourg — RAG Pipeline for Historical Russian Books

End-to-end pipeline: **book page photos → OCR → text cleaning → chapter splitting → chunking → pgvector → Q&A**.

## Architecture

```
images/ (book photos)
    │
    ▼
┌─────────────────────┐
│   OCR Pipeline      │  (ocr/)
│  • 3 GPU workers    │
│  • qwen2.5vl:3b     │
│  • parallel batch   │
└─────────┬───────────┘
          ▼
    raw_text/ (per-page .txt)
          │
          ▼
    combined.txt (with --- separators)
          │
          ▼
┌─────────────────────┐
│   RAG Pipeline      │  (rag/)
│  • split chapters   │
│  • chunk stories    │
│  • pgvector ingest  │
│  • local LLM query  │
└─────────┬───────────┘
          ▼
       Q&A
```

## Quick Start

### 1. Prerequisites

- **GPU**: 3× NVIDIA (RTX 3070 + 2× Quadro P2000) or any CUDA/Vulkan GPUs
- **Ollama** with models:
  ```bash
  ollama pull qwen2.5vl:3b
  ollama pull qwen3-embedding:4b
  ollama pull qwen3-raised-context-9b  # or your 8B chat model
  ```
- **PostgreSQL + pgvector** on port 5555:
  ```bash
  docker run -d --name pgvector \
    -e POSTGRES_PASSWORD=postgres \
    -p 5555:5432 \
    pgvector/pgvector:pg16
  ```

### 2. Install Python deps

```bash
pip install -r requirements.txt
```

### 3. Add book photos

```bash
cp /path/to/photos/*.jpeg data/images/
```

### 4. Run OCR Pipeline

```bash
# Start 3 GPU workers (RTX 3070 on 11435, Quadros on 11436/11437)
./ocr/cluster/start_cluster.sh

# Process all images in parallel
python ocr/ocr_batch.py --limit 0

# Stop workers
./ocr/cluster/stop_cluster.sh
```

Output: `data/raw_text/IMG_XXXX.txt`

### 5. Concatenate & Clean

```bash
# Concatenate with --- separators
python ocr/concat_texts.py

# Manually review/edit data/combined.txt, then ask LLM to:
# - Fix OCR errors
# - Create logical story sequence
# - Save as RAG/code_artifact.md
```

### 6. Run RAG Pipeline

```bash
# Split into chapters (separated by ---)
python rag/prepare/split_chapters.py

# Chunk each chapter (800 chars, 150 overlap)
python rag/prepare/chunk_stories.py

# Initialize pgvector table
psql -h localhost -p 5555 -U postgres -d rag_db -f rag/schema/init_pgvector.sql

# Ingest chunks with embeddings
python rag/ingest/pgvector_ingest.py
```

### 7. Query

```bash
python rag/query/ask.py
```

## Project Structure

```
StoriesOfFribourg/
├── .gitignore
├── README.md
├── requirements.txt
├── ocr/                    # OCR Pipeline
│   ├── cluster/
│   │   ├── start_cluster.sh
│   │   └── stop_cluster.sh
│   ├── ocr_batch.py        # Main parallel OCR (Ollama API)
│   ├── phase1_encode.py    # Vision encoding (llama-cpp-python)
│   ├── phase2_generate.py  # LLM generation (llama-cpp-python)
│   ├── concat_texts.py     # Combine .txt with ---
│   └── prompts/
│       └── ocr_prompt.md
├── rag/                    # RAG Pipeline
│   ├── prepare/
│   │   ├── split_chapters.py
│   │   └── chunk_stories.py
│   ├── ingest/
│   │   └── pgvector_ingest.py
│   ├── query/
│   │   └── ask.py
│   └── schema/
│       └── init_pgvector.sql
├── shared/                 # Common utilities
│   ├── config.py
│   └── utils.py
└── data/                   # .gitignored runtime data
    ├── images/
    ├── raw_text/
    ├── chapters/
    ├── chunks/
    ├── embeddings/
    └── combined.txt
```

## GPU Worker Config

| Port | GPU | Model | VRAM | Context |
|------|-----|-------|------|---------|
| 11435 | RTX 3070 | qwen2.5vl:3b | 8 GB | 3072 |
| 11436 | Quadro P2000 #1 | qwen2.5vl:3b | 5 GB | 2048 |
| 11437 | Quadro P2000 #2 | qwen2.5vl:3b | 5 GB | 2048 |

Workers use `OLLAMA_MODELS=/usr/share/ollama/.ollama/models` for shared model storage.

## Alternative: 2-Phase Pipeline (llama-cpp-python)

```bash
# Phase 1: Vision encoding on RTX 3070 only
python ocr/phase1_encode.py --batch-size 4

# Phase 2: LLM generation on all 3 GPUs
python ocr/phase2_generate.py
```

This avoids Ollama overhead but requires `llama-cpp-python` compiled with GGML_VULKAN=1 for Quadros.

## License

MIT
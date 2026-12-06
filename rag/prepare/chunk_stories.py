#!/usr/bin/env python3
"""
Chunk chapter files into smaller pieces for embedding.
Reads from data/chapters/, writes to data/chunks/
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from shared.config import CHAPTERS_DIR, CHUNKS_DIR, CHUNK_SIZE, CHUNK_OVERLAP

def main():
    input_dir = CHAPTERS_DIR
    output_dir = CHUNKS_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    txt_files = sorted(input_dir.glob("*.txt"))
    if not txt_files:
        print(f"No .txt files found in {input_dir}")
        sys.exit(1)

    chunk_size = CHUNK_SIZE
    overlap = CHUNK_OVERLAP

    for file_path in txt_files:
        content = file_path.read_text(encoding="utf-8")
        lines = content.splitlines()

        if not lines:
            continue

        title = lines[0] + "\n"
        text = "\n".join(lines[1:]) if len(lines) > 1 else ""

        if not text:
            continue

        base_name = file_path.stem  # e.g., "Text_1"
        chunk_idx = 1

        if len(text) < chunk_size:
            out_file = output_dir / f"{base_name}_{chunk_idx}.txt"
            out_file.write_text(title + text, encoding="utf-8")
            chunk_idx += 1
        else:
            start = 0
            while start < len(text):
                end = start + chunk_size
                chunk_text = text[start:end]
                out_file = output_dir / f"{base_name}_{chunk_idx}.txt"
                out_file.write_text(title + chunk_text, encoding="utf-8")
                chunk_idx += 1
                start = end - overlap

    print(f"Chunked {len(txt_files)} chapters into {output_dir}")

if __name__ == '__main__':
    main()
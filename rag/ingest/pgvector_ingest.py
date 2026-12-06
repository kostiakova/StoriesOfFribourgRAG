#!/usr/bin/env python3
"""
Ingest chunked stories into PostgreSQL/pgvector with embeddings.
Reads from data/chunks/, writes to pgvector database.
"""

import sys
import hashlib
import re
from pathlib import Path

import ollama
import psycopg
from pgvector.psycopg import register_vector

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from shared.config import PGVECTOR_CONN, EMBED_MODEL, CHUNKS_DIR

FILENAME_RE = re.compile(r"^Text_(\d+)_(\d+)\.txt$")


def sha256(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


def main():
    files = sorted(CHUNKS_DIR.glob("Text_*_*.txt"))
    print(f"Найдено файлов: {len(files)}")

    if not files:
        print("No chunk files found. Run chunk_stories.py first.")
        sys.exit(1)

    with psycopg.connect(PGVECTOR_CONN) as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            cur.execute("SELECT content_hash FROM story_chunks;")
            seen_hashes = {row[0] for row in cur.fetchall()}

            added = 0
            for path in files:
                match = FILENAME_RE.match(path.name)
                if not match:
                    print(f"[!] Пропуск (не совпало имя): {path.name}")
                    continue

                content = path.read_text(encoding="utf-8")
                lines = content.splitlines()
                if not lines:
                    continue

                story_title = lines[0]
                chunk_num = int(match.group(2))
                text = "\n".join(lines[1:]) if len(lines) > 1 else ""
                if not text:
                    continue

                c_hash = sha256(text)
                if c_hash in seen_hashes:
                    continue

                vec = ollama.embed(model=EMBED_MODEL, input=text)["embeddings"][0]

                cur.execute(
                    """
                    INSERT INTO story_chunks
                        (source_file, story_title, chunk_index, content, content_hash, embedding)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    ON CONFLICT (content_hash) DO NOTHING;
                    """,
                    (
                        path.name,
                        story_title,
                        chunk_num,
                        text,
                        c_hash,
                        vec,
                    ),
                )
                seen_hashes.add(c_hash)
                added += 1
                print(f"[+] {path.name} -> История {story_title}, чанк {chunk_num}")

        conn.commit()

    print(f"Готово. Новых чанков добавлено: {added}")


if __name__ == "__main__":
    main()
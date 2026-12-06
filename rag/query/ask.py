#!/usr/bin/env python3
"""
Query the RAG system for stories and legends.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from shared.config import PGVECTOR_CONN, EMBED_MODEL, CHAT_MODEL, TOP_K

import ollama
import psycopg
from pgvector.psycopg import register_vector


def retrieve_chunks(question: str, top_k: int = TOP_K) -> list[dict]:
    query_vec = ollama.embed(model=EMBED_MODEL, input=question)["embeddings"][0]

    with psycopg.connect(PGVECTOR_CONN) as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    story_title,
                    chunk_index,
                    source_file,
                    content,
                    (embedding::halfvec(2560) <=> %s::halfvec(2560)) AS distance
                FROM story_chunks
                ORDER BY embedding::halfvec(2560) <=> %s::halfvec(2560)
                LIMIT %s;
                """,
                (query_vec, query_vec, top_k),
            )
            rows = cur.fetchall()

    return [
        {
            "story_title": r[0],
            "chunk_index": r[1],
            "source_file": r[2],
            "content": r[3],
            "distance": float(r[4]),
        }
        for r in rows
    ]


def generate_answer(question: str, chunks: list[dict]) -> str:
    context_blocks = []
    for i, ch in enumerate(chunks, start=1):
        context_blocks.append(
            f"[Фрагмент {i} | {ch['story_title']}, чанк {ch['chunk_index']}, файл {ch['source_file']}]\n"
            f"{ch['content']}"
        )
    context_text = "\n\n---\n\n".join(context_blocks)

    system_prompt = (
        "Ты помощник по историям и легендам. Отвечай строго на основе переданных фрагментов текста. "
        "Если в фрагментах нет прямого ответа, честно скажи об этом и не выдумывай факты. "
        "Отвечай на русском языке, кратко и по делу."
    )

    user_prompt = (
        f"Контекст из базы знаний:\n{context_text}\n\n"
        f"Вопрос пользователя: {question}"
    )

    resp = ollama.chat(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        options={"temperature": 0.2},
    )
    return resp["message"]["content"]


def main():
    print(f"RAG готов (поиск: {EMBED_MODEL}, генерация: {CHAT_MODEL}). Введите вопрос или 'exit'.\n")
    while True:
        question = input("Вопрос: ").strip()
        if not question:
            continue
        if question.lower() in {"exit", "quit", "выход"}:
            break

        chunks = retrieve_chunks(question, top_k=TOP_K)
        if not chunks:
            print("В базе пока нет чанков.\n")
            continue

        print("\n--- Найденные чанки ---")
        for ch in chunks:
            print(f"* {ch['story_title']} #{ch['chunk_index']} (dist={ch['distance']:.4f})")

        answer = generate_answer(question, chunks)
        print(f"\nОтвет:\n{answer}\n" + "=" * 50 + "\n")


if __name__ == "__main__":
    main()
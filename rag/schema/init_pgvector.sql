-- PostgreSQL + pgvector schema for StoriesOfFribourg RAG
-- Run: psql -h localhost -p 5555 -U postgres -d rag_db -f init_pgvector.sql

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS halfvec;

CREATE TABLE IF NOT EXISTS story_chunks (
    id              BIGSERIAL PRIMARY KEY,
    source_file     TEXT NOT NULL,
    story_title     TEXT NOT NULL,
    chunk_index     INT  NOT NULL,
    content         TEXT NOT NULL,
    content_hash    CHAR(64) NOT NULL UNIQUE,
    embedding       HALFVEC(2560) NOT NULL,
    created_at      TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_story_chunks_embedding
    ON story_chunks USING hnsw (embedding halfvec_ip_ops);

CREATE INDEX IF NOT EXISTS idx_story_chunks_story_title
    ON story_chunks (story_title);

CREATE INDEX IF NOT EXISTS idx_story_chunks_source_file
    ON story_chunks (source_file);

-- Example query:
-- SELECT story_title, chunk_index, content,
--        (embedding::halfvec(2560) <=> $1::halfvec(2560)) AS distance
-- FROM story_chunks
-- ORDER BY embedding::halfvec(2560) <=> $1::halfvec(2560)
-- LIMIT 4;
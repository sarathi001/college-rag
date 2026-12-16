-- College RAG assistant — pgvector schema
-- Run once against your database:
--   psql "$DATABASE_URL" -f sql/schema.sql
--
-- NOTE: the vector dimension below (1024) matches BAAI/bge-m3.
-- If you switch embedding models you must change it AND re-embed everything;
-- vectors from different models are not comparable.

CREATE EXTENSION IF NOT EXISTS vector;

-- ---------------------------------------------------------------------------
-- colleges: one row per institution. Mirrors config/colleges.yaml.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS colleges (
    id              TEXT PRIMARY KEY,
    name            TEXT NOT NULL,
    base_url        TEXT NOT NULL,
    last_refresh_at TIMESTAMPTZ,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- ---------------------------------------------------------------------------
-- pages: one row per crawled URL. content_hash drives incremental refresh —
-- if the hash is unchanged we skip re-chunking and re-embedding that page.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS pages (
    id              BIGSERIAL PRIMARY KEY,
    college_id      TEXT NOT NULL REFERENCES colleges(id) ON DELETE CASCADE,
    url             TEXT NOT NULL,
    title           TEXT,
    page_type       TEXT NOT NULL DEFAULT 'general',
    source_kind     TEXT NOT NULL DEFAULT 'html',   -- html | pdf
    content_hash    TEXT NOT NULL,
    char_count      INTEGER NOT NULL DEFAULT 0,
    last_scraped_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_changed_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (college_id, url)
);

-- For PDFs: hash of the downloaded file. A refresh compares it BEFORE parsing,
-- so an unchanged PDF costs a download and nothing else.
ALTER TABLE pages ADD COLUMN IF NOT EXISTS source_hash TEXT;

CREATE INDEX IF NOT EXISTS pages_college_idx ON pages (college_id);
CREATE INDEX IF NOT EXISTS pages_type_idx    ON pages (college_id, page_type);

-- ---------------------------------------------------------------------------
-- chunks: the retrievable units. Every chunk carries its source_url so every
-- answer can cite the official page it came from.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS chunks (
    id              BIGSERIAL PRIMARY KEY,
    page_id         BIGINT NOT NULL REFERENCES pages(id) ON DELETE CASCADE,
    college_id      TEXT NOT NULL REFERENCES colleges(id) ON DELETE CASCADE,
    chunk_index     INTEGER NOT NULL,
    content         TEXT NOT NULL,
    source_url      TEXT NOT NULL,
    page_title      TEXT,
    page_type       TEXT NOT NULL DEFAULT 'general',
    source_kind     TEXT NOT NULL DEFAULT 'html',
    embedding       vector(1024),
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (page_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS chunks_college_idx ON chunks (college_id);

-- ANN index for cosine similarity. HNSW gives better recall/latency than
-- IVFFlat and needs no training step, which suits an index that is rebuilt
-- incrementally on every refresh.
CREATE INDEX IF NOT EXISTS chunks_embedding_idx
    ON chunks USING hnsw (embedding vector_cosine_ops);

-- Full-text column for hybrid search (keyword recall on exact terms like
-- "B.Tech CSE" or a specific date, where pure vector search can miss).
ALTER TABLE chunks
    ADD COLUMN IF NOT EXISTS content_tsv tsvector
    GENERATED ALWAYS AS (to_tsvector('english', content)) STORED;

CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON chunks USING gin (content_tsv);

-- ---------------------------------------------------------------------------
-- chat_sessions / chat_messages: conversational memory.
--
-- This exists so a follow-up like "what about hostel fees?" can carry the
-- college forward from the previous turn. Stored in Postgres rather than in
-- process memory so it survives a reload and works across workers.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS chat_sessions (
    id              TEXT PRIMARY KEY,
    last_college_id TEXT REFERENCES colleges(id) ON DELETE SET NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chat_messages (
    id          BIGSERIAL PRIMARY KEY,
    session_id  TEXT NOT NULL REFERENCES chat_sessions(id) ON DELETE CASCADE,
    role        TEXT NOT NULL,              -- user | assistant
    content     TEXT NOT NULL,
    college_id  TEXT,                       -- which college this turn was about
    route       TEXT,                       -- college | general | clarify | ...
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS chat_messages_session_idx
    ON chat_messages (session_id, created_at);

-- ---------------------------------------------------------------------------
-- refresh_runs: audit trail so you can see what each refresh actually changed.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS refresh_runs (
    id              BIGSERIAL PRIMARY KEY,
    college_id      TEXT NOT NULL REFERENCES colleges(id) ON DELETE CASCADE,
    started_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    finished_at     TIMESTAMPTZ,
    status          TEXT NOT NULL DEFAULT 'running',  -- running | success | failed
    pages_seen      INTEGER NOT NULL DEFAULT 0,
    pages_changed   INTEGER NOT NULL DEFAULT 0,
    pages_removed   INTEGER NOT NULL DEFAULT 0,
    chunks_written  INTEGER NOT NULL DEFAULT 0,
    error           TEXT
);

CREATE INDEX IF NOT EXISTS refresh_runs_college_idx
    ON refresh_runs (college_id, started_at DESC);

-- ---------------------------------------------------------------------------
-- refresh_requests: the refresh queue.
--
-- On AWS the crawl runs on a separate GPU worker, not on the app server. The
-- app (POST /refresh, `cli queue`) only adds a row here; the worker picks up
-- pending rows when it boots, runs them, records the outcome, and powers off.
-- Per-college progress is in refresh_runs; this table tracks the job as a whole.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS refresh_requests (
    id            BIGSERIAL PRIMARY KEY,
    college_ids   TEXT[] NOT NULL,                  -- resolved at queue time
    force         BOOLEAN NOT NULL DEFAULT false,
    status        TEXT NOT NULL DEFAULT 'pending',  -- pending | running | done | failed
    requested_by  TEXT,                             -- api | cli
    requested_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    started_at    TIMESTAMPTZ,
    finished_at   TIMESTAMPTZ,
    worker        TEXT,                             -- hostname that ran it
    results       JSONB,                            -- one entry per college
    error         TEXT
);

CREATE INDEX IF NOT EXISTS refresh_requests_status_idx
    ON refresh_requests (status, id);

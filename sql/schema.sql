-- Knowledge store schema.
-- {dim} is replaced with the embedding dimension at `kb init-db` time.
-- Principle: documents (and the files in the document store) are the system of record.
-- Everything in `chunks` is derived and can be rebuilt with `kb reindex`.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS kb_meta (
    key   text PRIMARY KEY,
    value text NOT NULL
);

CREATE TABLE IF NOT EXISTS documents (
    id            uuid PRIMARY KEY,
    source_uri    text NOT NULL UNIQUE,          -- e.g. local://handbook/policies/travel.md, upload://x.pdf
    title         text NOT NULL,
    mime_type     text,
    content_hash  text NOT NULL,                 -- sha256 of the raw bytes, drives incremental ingest
    version       int  NOT NULL DEFAULT 1,
    acl_groups    text[] NOT NULL DEFAULT '{everyone}',
    metadata      jsonb NOT NULL DEFAULT '{}',   -- tags, folder, ext, frontmatter
    store_key     text NOT NULL,                 -- where raw + content.md live in the document store
    char_count    int  NOT NULL DEFAULT 0,
    created_at    timestamptz NOT NULL DEFAULT now(),
    updated_at    timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunks (
    id              bigserial PRIMARY KEY,
    document_id     uuid NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    ord             int  NOT NULL,
    heading_path    text NOT NULL DEFAULT '',
    content         text NOT NULL,
    context         text,                        -- optional LLM-written note placing the chunk in its doc
    token_count     int  NOT NULL,
    acl_groups      text[] NOT NULL,             -- copied from the document so filters run in one index scan
    metadata        jsonb NOT NULL DEFAULT '{}',
    embedding       vector({dim}) NOT NULL,
    embedding_model text NOT NULL,
    tsv tsvector GENERATED ALWAYS AS (
        setweight(to_tsvector('english', coalesce(heading_path, '')), 'A') ||
        setweight(to_tsvector('english', coalesce(context, '')), 'B') ||
        setweight(to_tsvector('english', content), 'C')
    ) STORED,
    UNIQUE (document_id, ord)
);

CREATE INDEX IF NOT EXISTS chunks_tsv_idx       ON chunks USING gin (tsv);
CREATE INDEX IF NOT EXISTS chunks_embedding_idx ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS chunks_acl_idx       ON chunks USING gin (acl_groups);
CREATE INDEX IF NOT EXISTS chunks_metadata_idx  ON chunks USING gin (metadata jsonb_path_ops);
CREATE INDEX IF NOT EXISTS chunks_document_idx  ON chunks (document_id);
CREATE INDEX IF NOT EXISTS documents_acl_idx    ON documents USING gin (acl_groups);

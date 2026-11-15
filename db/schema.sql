-- Schema for the CS search engine.
CREATE EXTENSION IF NOT EXISTS pg_trgm;
CREATE EXTENSION IF NOT EXISTS fuzzystrmatch;

-- array_to_string is only STABLE; wrap it as IMMUTABLE for use in a
-- generated column (safe for TEXT[] elements).
CREATE OR REPLACE FUNCTION immutable_tags_text(t text[])
RETURNS text LANGUAGE sql IMMUTABLE PARALLEL SAFE
AS $$ SELECT coalesce(array_to_string(t, ' '), '') $$;

CREATE TABLE IF NOT EXISTS documents (
    id            BIGSERIAL PRIMARY KEY,
    source        TEXT NOT NULL,
    source_id     TEXT NOT NULL,
    title         TEXT NOT NULL,
    body          TEXT NOT NULL,
    question_body TEXT NOT NULL DEFAULT '',
    answer_body   TEXT NOT NULL DEFAULT '',
    intro         TEXT NOT NULL DEFAULT '',
    url           TEXT NOT NULL DEFAULT '',
    tags          TEXT[] NOT NULL DEFAULT '{}',
    score         INT NOT NULL DEFAULT 0,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    search_vec    TSVECTOR GENERATED ALWAYS AS (
        setweight(to_tsvector('english', coalesce(title, '')), 'A')
        || setweight(to_tsvector('english', immutable_tags_text(tags)), 'B')
        || setweight(to_tsvector('english', coalesce(body, '')), 'C')
    ) STORED,
    UNIQUE (source, source_id)
);

CREATE INDEX IF NOT EXISTS documents_search_vec_gin ON documents USING GIN (search_vec);
CREATE INDEX IF NOT EXISTS documents_title_trgm_gin ON documents USING GIN (title gin_trgm_ops);
CREATE INDEX IF NOT EXISTS documents_tags_gin ON documents USING GIN (tags);

-- Migrations for pre-existing installations.
ALTER TABLE documents ADD COLUMN IF NOT EXISTS question_body TEXT NOT NULL DEFAULT '';
ALTER TABLE documents ADD COLUMN IF NOT EXISTS answer_body   TEXT NOT NULL DEFAULT '';
ALTER TABLE documents ADD COLUMN IF NOT EXISTS intro         TEXT NOT NULL DEFAULT '';

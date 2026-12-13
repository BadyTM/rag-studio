-- Chunks and embeddings: what retrieval searches.
--
-- A chunk set is the library chunked with one parsing + chunking configuration.
-- Vectors are not tied to chunk sets: they are cached by (embedding model, sha256
-- of the exact text embedded), so a chunk that comes out the same under two
-- configurations is embedded once.

CREATE TABLE chunk_sets (
    id         INTEGER PRIMARY KEY,
    hash       TEXT    NOT NULL UNIQUE,     -- of the canonical parsing + chunking JSON
    params     TEXT    NOT NULL,            -- that JSON
    created_at TEXT    NOT NULL
);

CREATE TABLE chunk_set_documents (
    set_id      INTEGER NOT NULL REFERENCES chunk_sets(id) ON DELETE CASCADE,
    doc_id      INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_count INTEGER NOT NULL,
    chars_per_token REAL NOT NULL,          -- the ratio sizes in tokens were converted with
    built_at    TEXT    NOT NULL,
    PRIMARY KEY (set_id, doc_id)
);

CREATE TABLE chunks (
    id         INTEGER PRIMARY KEY,
    set_id     INTEGER NOT NULL REFERENCES chunk_sets(id) ON DELETE CASCADE,
    doc_id     INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    seq        INTEGER NOT NULL,            -- 1-based order within the document
    start      INTEGER NOT NULL,            -- [start, end) in the cleaned text the set's parsing gives
    "end"      INTEGER NOT NULL,
    raw_start  INTEGER NOT NULL,            -- [raw_start, raw_end) in the document's raw text
    raw_end    INTEGER NOT NULL,
    page       INTEGER NOT NULL,            -- page of raw_start
    heading    TEXT,
    body       TEXT    NOT NULL,            -- the chunk's cleaned text
    prefix     TEXT    NOT NULL DEFAULT '', -- title/heading put in front when embedding
    tokens     INTEGER NOT NULL             -- estimated, prefix included
);
CREATE INDEX chunks_set_doc ON chunks (set_id, doc_id, seq);

-- An embedding model as it was when it embedded: a re-pulled model with new
-- weights has a new digest and so new vectors.
CREATE TABLE embedding_models (
    id           INTEGER PRIMARY KEY,
    key          TEXT    NOT NULL UNIQUE,   -- provider|name|digest|query prefix|document prefix
    provider     TEXT    NOT NULL,
    name         TEXT    NOT NULL,
    digest       TEXT    NOT NULL,
    dims         INTEGER,                   -- known after the first vector
    query_prefix TEXT    NOT NULL DEFAULT '',
    doc_prefix   TEXT    NOT NULL DEFAULT '',
    created_at   TEXT    NOT NULL
);

CREATE TABLE embeddings (
    model_id INTEGER NOT NULL REFERENCES embedding_models(id) ON DELETE CASCADE,
    text_sha TEXT    NOT NULL,              -- sha256 of the exact string sent: model prefix + chunk prefix + body
    vector   BLOB    NOT NULL,              -- float16, dims values
    PRIMARY KEY (model_id, text_sha)
) WITHOUT ROWID;

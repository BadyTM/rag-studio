-- Every call to an external model, and per-document token measurements.
--
-- usage_log is where every total the UI shows comes from;
-- core/llm and core/embed write to it, nothing else does.

CREATE TABLE usage_log (
    id                 INTEGER PRIMARY KEY,
    at                 TEXT    NOT NULL,
    provider           TEXT    NOT NULL,            -- 'anthropic', 'ollama'
    backend            TEXT    NOT NULL,            -- 'api', 'cli', 'ollama'
    model              TEXT    NOT NULL,
    purpose            TEXT    NOT NULL,            -- 'count_tokens', 'answer', 'judge', ...
    input_tokens       INTEGER NOT NULL DEFAULT 0,  -- billed tokens; count_tokens bills none
    output_tokens      INTEGER NOT NULL DEFAULT 0,
    cache_read_tokens  INTEGER NOT NULL DEFAULT 0,
    cache_write_tokens INTEGER NOT NULL DEFAULT 0,
    cost_usd           REAL    NOT NULL DEFAULT 0,  -- what was actually paid
    api_equiv_usd      REAL    NOT NULL DEFAULT 0,  -- what the API would have charged (subscription, Ollama)
    latency_ms         INTEGER,
    error              TEXT,                        -- an error code, NULL when the call succeeded
    run_id             INTEGER
);
CREATE INDEX usage_log_at ON usage_log (at);

-- Characters per token for a document, measured on its cleaned text.
-- Token counts are model-specific, hence one row per model.
CREATE TABLE token_calibrations (
    doc_id      INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    model       TEXT    NOT NULL,
    chars       INTEGER NOT NULL,                   -- characters measured
    tokens      INTEGER NOT NULL,                   -- tokens they came to
    measured_at TEXT    NOT NULL,
    PRIMARY KEY (doc_id, model)
);

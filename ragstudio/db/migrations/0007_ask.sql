-- Ask mode: conversations over the whole library, and document summaries for routing.
--
-- An assistant message keeps everything needed to show it again without asking
-- anything: its sources with raw spans, the citations mapped
-- from them (rule 2), the closest passages when nothing was found, and the costs.

CREATE TABLE conversations (
    id         INTEGER PRIMARY KEY,
    title      TEXT    NOT NULL,
    config     TEXT    NOT NULL,            -- JSON: the normalized configuration it answers with
    label      TEXT    NOT NULL,            -- where that configuration came from, as the composer shows it
    doc_ids    TEXT,                        -- JSON [doc_id], NULL for the whole library
    created_at TEXT    NOT NULL,
    updated_at TEXT    NOT NULL
);

CREATE TABLE messages (
    id              INTEGER PRIMARY KEY,
    conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    seq             INTEGER NOT NULL,
    role            TEXT    NOT NULL CHECK (role IN ('user', 'assistant')),
    text            TEXT    NOT NULL,
    status          TEXT    NOT NULL DEFAULT 'done'
                    CHECK (status IN ('done', 'not_found', 'stopped', 'failed')),
    standalone      TEXT,                   -- the condensed question retrieval used, for a follow-up
    error_code      TEXT,
    citations       TEXT,                   -- JSON, as answer.read() made them
    sources         TEXT,                   -- JSON: the numbered sources the model read
    closest         TEXT,                   -- JSON: near misses, shown when nothing was found
    meta            TEXT,                   -- JSON: stages, tokens, model, cost, time
    created_at      TEXT    NOT NULL
);
CREATE INDEX messages_conversation ON messages(conversation_id, seq);

-- One short summary per document and model, written once; routing embeds it.
CREATE TABLE document_summaries (
    doc_id     INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    model      TEXT    NOT NULL,
    summary    TEXT    NOT NULL,
    created_at TEXT    NOT NULL,
    PRIMARY KEY (doc_id, model)
);

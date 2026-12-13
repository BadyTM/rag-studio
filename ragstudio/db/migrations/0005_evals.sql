-- Eval sets: questions with verbatim evidence, scored against retrieval.
--
-- Evidence is a quote found in a document's raw text, stored with its raw span;
-- quotes are verbatim, never edited. A generated question whose quote cannot be
-- found is kept as `rejected` so the generator's misses stay visible, and is never scored.

CREATE TABLE eval_sets (
    id         INTEGER PRIMARY KEY,
    name       TEXT    NOT NULL,
    generator  TEXT,                        -- JSON {backend, model}, NULL for a hand-made set
    options    TEXT    NOT NULL DEFAULT '{}',   -- JSON: what the generator was asked for
    created_at TEXT    NOT NULL
);

-- The tuning corpus: the documents questions come from, plus distractors.
CREATE TABLE eval_set_documents (
    set_id INTEGER NOT NULL REFERENCES eval_sets(id) ON DELETE CASCADE,
    doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    role   TEXT    NOT NULL CHECK (role IN ('source', 'distractor')),
    PRIMARY KEY (set_id, doc_id)
);

CREATE TABLE eval_questions (
    id          INTEGER PRIMARY KEY,
    set_id      INTEGER NOT NULL REFERENCES eval_sets(id) ON DELETE CASCADE,
    kind        TEXT    NOT NULL CHECK (kind IN ('factual', 'multi_hop', 'unanswerable', 'follow_up')),
    question    TEXT    NOT NULL,
    answer      TEXT    NOT NULL DEFAULT '',    -- the reference answer
    previous    TEXT,                           -- JSON {question, answer}: the scripted turn before a follow-up
    split       TEXT    NOT NULL CHECK (split IN ('train', 'test')),
    status      TEXT    NOT NULL CHECK (status IN ('validated', 'edited', 'rejected')),
    reject_code TEXT,
    model       TEXT,                           -- the generator model, NULL when written by hand
    created_at  TEXT    NOT NULL,
    updated_at  TEXT    NOT NULL
);
CREATE INDEX eval_questions_set ON eval_questions(set_id);

CREATE TABLE eval_evidence (
    id          INTEGER PRIMARY KEY,
    question_id INTEGER NOT NULL REFERENCES eval_questions(id) ON DELETE CASCADE,
    seq         INTEGER NOT NULL,
    doc_id      INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    quote       TEXT    NOT NULL,               -- as the generator (or the user) wrote it
    raw_start   INTEGER,                        -- NULL when the quote was not found
    raw_end     INTEGER,
    page        INTEGER
);
CREATE INDEX eval_evidence_question ON eval_evidence(question_id);

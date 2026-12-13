-- Judged answers.
--
-- An experiment may answer every question and have a judge model grade the
-- answers. The judge is fixed when the experiment is made:
-- runs judged by different models are never compared. NULL = retrieval only.
ALTER TABLE experiments ADD COLUMN judge TEXT;   -- JSON {backend, model}

-- Follow-up questions rewritten to stand alone, per rewriting model, so a sweep
-- (or scoring again) asks the model once per question rather than once per run.
CREATE TABLE rewrites (
    model      TEXT NOT NULL,      -- backend:model
    sha256     TEXT NOT NULL,      -- of the rewriting prompt
    text       TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (model, sha256)
);

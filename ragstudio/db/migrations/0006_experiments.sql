-- Experiments: a sweep of configurations scored on an eval set.
--
-- A run is one configuration on one split. Runs are created `pending` when the
-- sweep is made and finished one by one, so a sweep interrupted by closing the
-- app resumes where it stopped. Per-question results are kept so two runs can
-- be compared question by question and differences tested pairwise.

CREATE TABLE experiments (
    id          INTEGER PRIMARY KEY,
    name        TEXT    NOT NULL,
    eval_set_id INTEGER NOT NULL REFERENCES eval_sets(id) ON DELETE CASCADE,
    base        TEXT    NOT NULL,           -- JSON: the normalized configuration every run starts from
    grid        TEXT    NOT NULL,           -- JSON {"stage.field": [values]}
    created_at  TEXT    NOT NULL
);

CREATE TABLE experiment_runs (
    id            INTEGER PRIMARY KEY,
    experiment_id INTEGER NOT NULL REFERENCES experiments(id) ON DELETE CASCADE,
    seq           INTEGER NOT NULL,
    split         TEXT    NOT NULL CHECK (split IN ('train', 'test')),
    config        TEXT    NOT NULL,         -- JSON: the full normalized configuration
    changes       TEXT    NOT NULL,         -- JSON {"stage.field": value}: what differs from the base
    status        TEXT    NOT NULL CHECK (status IN ('pending', 'done', 'failed')),
    error_code    TEXT,
    summary       TEXT,                     -- JSON: score.summarize
    results       TEXT,                     -- JSON: one row per question
    chunks        INTEGER,                  -- chunks searched
    started_at    TEXT,
    finished_at   TEXT
);
CREATE INDEX experiment_runs_experiment ON experiment_runs(experiment_id);

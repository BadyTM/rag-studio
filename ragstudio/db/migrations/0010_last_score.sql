-- The last score of each eval set, so its results are still there after a restart.
CREATE TABLE eval_scores (
    set_id     INTEGER PRIMARY KEY REFERENCES eval_sets(id) ON DELETE CASCADE,
    score      TEXT NOT NULL,      -- JSON {split, config, summary, results}
    created_at TEXT NOT NULL
);

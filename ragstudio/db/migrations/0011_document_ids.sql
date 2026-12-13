-- A document id is never given out twice.
--
-- documents.id is a plain INTEGER PRIMARY KEY, so SQLite would give a deleted
-- newest document's id to the next import. Messages, experiment results and
-- eval scores keep doc_ids in JSON, and a reused id would make an old citation
-- open another PDF. Rebuilding the table with AUTOINCREMENT
-- would cascade-delete its children, so the highest id ever used is kept here
-- instead, and repo.add_document takes the next one from it.
CREATE TABLE id_watermarks (
    name    TEXT    PRIMARY KEY,
    last_id INTEGER NOT NULL
);

-- Start above every id still in use or still named by stored JSON, in case one was already freed.
INSERT INTO id_watermarks (name, last_id) SELECT 'documents', COALESCE(MAX(id), 0) FROM (
    SELECT MAX(id) AS id FROM documents
    UNION ALL SELECT MAX(json_extract(s.value, '$.doc_id')) FROM messages m, json_each(m.sources) s
        WHERE json_valid(m.sources)
    UNION ALL SELECT MAX(json_extract(c.value, '$.doc_id')) FROM messages m, json_each(m.citations) c
        WHERE json_valid(m.citations)
    UNION ALL SELECT MAX(d.value) FROM conversations v, json_each(v.doc_ids) d WHERE json_valid(v.doc_ids)
    UNION ALL SELECT MAX(json_extract(t.value, '$.doc_id'))
        FROM experiment_runs r, json_each(r.results) q, json_each(q.value, '$.top') t
        WHERE json_valid(r.results)
);

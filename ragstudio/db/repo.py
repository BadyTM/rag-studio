"""All database access goes through here.

Reads open a short-lived connection of their own; writes go to the writer
thread. Nothing outside this module writes SQL.
"""

import json
from pathlib import Path
from typing import Any

from .. import config
from ..core import settings as settings_schema
from .connection import connect
from .writer import Writer


class Repo:
    def __init__(self, path: str | Path, writer: Writer):
        self.path = Path(path)
        self.writer = writer

    def _read(self, sql: str, params: tuple = ()) -> list:
        connection = connect(self.path)
        try:
            return connection.execute(sql, params).fetchall()
        finally:
            connection.close()

    def _one(self, sql: str, params: tuple = ()):
        rows = self._read(sql, params)
        return rows[0] if rows else None

    # Library ----------------------------------------------------------------

    _DOCUMENT_COLUMNS = "id, sha256, filename, stored_name, kind, title, language, page_count, char_count, added_at"

    def add_document(self, parsed, filename: str, stored_name: str) -> int:
        """Stores a parsed document, its raw text and its pages in one transaction."""
        now = config.utc_now()

        def insert(connection) -> int:
            # Never an id a deleted document had: stored JSON may still name it (migration 0011).
            doc_id = connection.execute(
                "UPDATE id_watermarks SET last_id = MAX(last_id, (SELECT COALESCE(MAX(id), 0) FROM documents)) + 1 "
                "WHERE name = 'documents' RETURNING last_id").fetchone()[0]
            connection.execute(
                "INSERT INTO documents (id, sha256, filename, stored_name, kind, title, language, "
                "page_count, char_count, added_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (doc_id, parsed.sha256, filename, stored_name, parsed.kind, parsed.title, parsed.language,
                 len(parsed.pages), len(parsed.raw_text), now),
            )
            connection.execute("INSERT INTO document_text (doc_id, raw_text) VALUES (?, ?)", (doc_id, parsed.raw_text))
            connection.executemany(
                "INSERT INTO document_pages (doc_id, page_no, raw_start, raw_end, width, height) VALUES (?, ?, ?, ?, ?, ?)",
                [(doc_id, number, page.start, page.end, page.width, page.height)
                 for number, page in enumerate(parsed.pages, 1)],
            )
            return doc_id

        return self.writer.write(insert)

    def documents(self) -> list[dict]:
        rows = self._read(f"SELECT {self._DOCUMENT_COLUMNS} FROM documents ORDER BY added_at DESC, id DESC")
        return [dict(row) for row in rows]

    def document(self, doc_id: int) -> dict | None:
        row = self._one(f"SELECT {self._DOCUMENT_COLUMNS} FROM documents WHERE id = ?", (doc_id,))
        return dict(row) if row else None

    def document_id_by_sha(self, sha256: str) -> int | None:
        row = self._one("SELECT id FROM documents WHERE sha256 = ?", (sha256,))
        return row["id"] if row else None

    def document_text(self, doc_id: int) -> str:
        row = self._one("SELECT raw_text FROM document_text WHERE doc_id = ?", (doc_id,))
        if row is None:
            raise KeyError(doc_id)
        return row["raw_text"]

    def document_pages(self, doc_id: int) -> list[dict]:
        rows = self._read("SELECT page_no, raw_start, raw_end, width, height FROM document_pages "
                          "WHERE doc_id = ? ORDER BY page_no", (doc_id,))
        return [dict(row) for row in rows]

    _CITING_QUESTIONS = ("SELECT DISTINCT q.id FROM eval_questions q JOIN eval_evidence e ON e.question_id = q.id "
                         "WHERE e.doc_id = ? AND q.status != 'rejected'")

    def citing_questions(self, doc_id: int) -> int:
        """Eval questions, not rejected, with evidence in the document."""
        return len(self._read(self._CITING_QUESTIONS, (doc_id,)))

    def delete_document(self, doc_id: int) -> int:
        """Deletes a document; its text, pages and evidence go with it (ON DELETE CASCADE).

        A question with evidence in it no longer has its evidence, so it is
        rejected in the same transaction rather than scored against what is left. Returns how many.
        """
        now = config.utc_now()

        def delete(connection) -> int:
            rejected = connection.execute(
                f"UPDATE eval_questions SET status = 'rejected', reject_code = 'document_deleted', updated_at = ? "
                f"WHERE id IN ({self._CITING_QUESTIONS})", (now, doc_id)).rowcount
            connection.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
            return rejected

        return self.writer.write(delete)

    # Tokens and usage -------------------------------------------------------

    def token_calibrations(self, doc_id: int | None = None) -> list[dict]:
        """Measured chars/token, newest first; for one document or all."""
        where, params = ("WHERE doc_id = ?", (doc_id,)) if doc_id is not None else ("", ())
        rows = self._read(f"SELECT doc_id, model, chars, tokens, measured_at FROM token_calibrations {where} "
                          "ORDER BY measured_at DESC, model", params)
        return [dict(row) for row in rows]

    def set_token_calibration(self, doc_id: int, model: str, chars: int, tokens: int) -> None:
        now = config.utc_now()
        self.writer.write(lambda connection: connection.execute(
            "INSERT INTO token_calibrations (doc_id, model, chars, tokens, measured_at) VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT(doc_id, model) DO UPDATE SET chars = excluded.chars, tokens = excluded.tokens, "
            "measured_at = excluded.measured_at",
            (doc_id, model, chars, tokens, now),
        ))

    _USAGE_FIELDS = ("provider", "backend", "model", "purpose", "input_tokens", "output_tokens",
                     "cache_read_tokens", "cache_write_tokens", "cost_usd", "api_equiv_usd",
                     "latency_ms", "error", "run_id")

    def log_usage(self, **fields) -> None:
        """One external model call. Only core/llm and core/embed call this."""
        unknown = set(fields) - set(self._USAGE_FIELDS)
        if unknown:
            raise ValueError(f"unknown usage fields: {sorted(unknown)}")
        columns = ["at", *fields]
        values = (config.utc_now(), *fields.values())
        sql = f"INSERT INTO usage_log ({', '.join(columns)}) VALUES ({', '.join('?' * len(columns))})"
        self.writer.write(lambda connection: connection.execute(sql, values))

    def usage(self) -> list[dict]:
        rows = self._read("SELECT * FROM usage_log ORDER BY id")
        return [dict(row) for row in rows]

    def call_latency(self, model: str) -> tuple[int, int]:
        """(calls, total ms) of a model's successful calls other than embedding, for time estimates.
        Summed in SQL: usage_log only grows, and estimates ask this once per model."""
        row = self._one("SELECT COUNT(*) AS calls, COALESCE(SUM(latency_ms), 0) AS ms FROM usage_log "
                        "WHERE model = ? AND purpose != 'embed' AND (error IS NULL OR error = '') "
                        "AND latency_ms > 0", (model,))
        return row["calls"], row["ms"]

    def embed_throughput(self, model: str) -> tuple[int, int]:
        """(input tokens, ms) of a model's successful embedding calls."""
        row = self._one("SELECT COALESCE(SUM(input_tokens), 0) AS tokens, COALESCE(SUM(latency_ms), 0) AS ms "
                        "FROM usage_log WHERE model = ? AND purpose = 'embed' AND (error IS NULL OR error = '') "
                        "AND input_tokens > 0 AND latency_ms > 0", (model,))
        return row["tokens"], row["ms"]

    def usage_totals(self, since: str) -> dict:
        """Calls, dollars paid and API-equivalent dollars logged at or after `since` (utc_now format)."""
        row = self._one("SELECT COUNT(*) AS calls, COALESCE(SUM(cost_usd), 0) AS cost_usd, "
                        "COALESCE(SUM(api_equiv_usd), 0) AS api_equiv_usd FROM usage_log WHERE at >= ?", (since,))
        return dict(row)

    # Embeddings -------------------------------------------------------------

    _MODEL_COLUMNS = "id, provider, name, digest, dims, query_prefix, doc_prefix"

    def embedding_model(self, provider: str, name: str, digest: str, query_prefix: str, doc_prefix: str) -> dict:
        """The row for this exact model (digest and prefixes included), created if new."""
        key = "|".join((provider, name, digest, query_prefix, doc_prefix))
        now = config.utc_now()
        self.writer.write(lambda connection: connection.execute(
            "INSERT OR IGNORE INTO embedding_models (key, provider, name, digest, query_prefix, doc_prefix, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)", (key, provider, name, digest, query_prefix, doc_prefix, now)))
        return dict(self._one(f"SELECT {self._MODEL_COLUMNS} FROM embedding_models WHERE key = ?", (key,)))

    def cached_vectors(self, model_id: int, shas: list[str]) -> dict:
        """{sha: float16 vector} for the shas already embedded with this model."""
        import numpy as np

        found = {}
        for start in range(0, len(shas), 500):
            batch = shas[start:start + 500]
            rows = self._read(f"SELECT text_sha, vector FROM embeddings WHERE model_id = ? "
                              f"AND text_sha IN ({', '.join('?' * len(batch))})", (model_id, *batch))
            found.update({row["text_sha"]: np.frombuffer(row["vector"], dtype=np.float16) for row in rows})
        return found

    def store_vectors(self, model_id: int, rows: list[tuple[str, bytes]], dims: int) -> None:
        def store(connection):
            connection.executemany("INSERT OR IGNORE INTO embeddings (model_id, text_sha, vector) VALUES (?, ?, ?)",
                                   [(model_id, sha, blob) for sha, blob in rows])
            connection.execute("UPDATE embedding_models SET dims = ? WHERE id = ? AND dims IS NULL", (dims, model_id))
        self.writer.write(store)

    def embedding_models(self) -> list[dict]:
        return [dict(row) for row in self._read(f"SELECT {self._MODEL_COLUMNS} FROM embedding_models ORDER BY id")]

    def clean_vectors(self, keep: set[str], drop_models: list[int]) -> dict:
        """Deletes every vector whose text is not in `keep` (sha256 of prefixed texts, any model),
        and the models in `drop_models` with all their vectors. {vectors, bytes} removed."""

        def clean(connection) -> dict:
            connection.execute("CREATE TEMP TABLE IF NOT EXISTS keep_shas (sha TEXT PRIMARY KEY) WITHOUT ROWID")
            connection.execute("DELETE FROM keep_shas")
            connection.executemany("INSERT OR IGNORE INTO keep_shas (sha) VALUES (?)", ((sha,) for sha in keep))
            dropped = ", ".join("?" * len(drop_models))
            doomed = (f"model_id IN ({dropped}) OR " if drop_models else "") + \
                "text_sha NOT IN (SELECT sha FROM keep_shas)"
            count, size = connection.execute(
                f"SELECT COUNT(*), COALESCE(SUM(LENGTH(vector)), 0) FROM embeddings WHERE {doomed}",
                tuple(drop_models)).fetchone()
            connection.execute(f"DELETE FROM embeddings WHERE {doomed}", tuple(drop_models))
            if drop_models:
                connection.execute(f"DELETE FROM embedding_models WHERE id IN ({dropped})", tuple(drop_models))
            connection.execute("DELETE FROM keep_shas")
            return {"vectors": count, "bytes": size}

        return self.writer.write(clean, timeout=600)

    def vacuum(self) -> None:
        """Gives freed pages back to the disk; SQLite keeps them in the file otherwise."""
        def vacuum(connection) -> None:
            connection.commit()
            connection.execute("VACUUM")
        self.writer.write(vacuum, timeout=600)

    def chunk_sets(self) -> list[dict]:
        return [{**dict(row), "params": json.loads(row["params"])}
                for row in self._read("SELECT id, params FROM chunk_sets ORDER BY id")]

    def chunk_texts(self) -> list[str]:
        """What every stored chunk embeds: its prefix and its text (index.embedded_text)."""
        return [row["prefix"] + row["body"] for row in self._read("SELECT prefix, body FROM chunks")]

    def asked_texts(self) -> list[str]:
        """Every question text anything has searched with: eval questions, the messages asked in
        Ask mode and their stand-alone rewrites, and every stored model reply (rewritten
        follow-ups, HyDE passages and multi-query lists among them)."""
        rows = self._read("SELECT question AS text FROM eval_questions "
                          "UNION SELECT text FROM messages WHERE role = 'user' "
                          "UNION SELECT standalone FROM messages WHERE standalone IS NOT NULL "
                          "UNION SELECT text FROM rewrites")
        return [row["text"] for row in rows]

    def embedding_cache_stats(self) -> list[dict]:
        rows = self._read("SELECT m.name, m.digest, m.dims, COUNT(e.text_sha) AS vectors, "
                          "COALESCE(SUM(LENGTH(e.vector)), 0) AS bytes FROM embedding_models m "
                          "LEFT JOIN embeddings e ON e.model_id = m.id GROUP BY m.id ORDER BY m.name")
        return [dict(row) for row in rows]

    # Chunk sets -------------------------------------------------------------

    def chunk_set(self, hash_: str, params: str) -> int:
        now = config.utc_now()
        self.writer.write(lambda connection: connection.execute(
            "INSERT OR IGNORE INTO chunk_sets (hash, params, created_at) VALUES (?, ?, ?)", (hash_, params, now)))
        return self._one("SELECT id FROM chunk_sets WHERE hash = ?", (hash_,))["id"]

    def find_chunk_set(self, hash_: str) -> int | None:
        """The set's id if it exists. For reads that must not create one."""
        row = self._one("SELECT id FROM chunk_sets WHERE hash = ?", (hash_,))
        return row["id"] if row else None

    def chunk_set_documents(self, set_id: int) -> dict[int, dict]:
        rows = self._read("SELECT doc_id, chunk_count, chars_per_token, cut_digest, built_at FROM chunk_set_documents "
                          "WHERE set_id = ?", (set_id,))
        return {row["doc_id"]: dict(row) for row in rows}

    def store_chunks(self, set_id: int, doc_id: int, chunks: list[dict], chars_per_token: float,
                     cut_digest: str | None = None) -> None:
        """Replaces a document's chunks in a set, in one transaction."""
        now = config.utc_now()

        def store(connection):
            connection.execute("DELETE FROM chunks WHERE set_id = ? AND doc_id = ?", (set_id, doc_id))
            connection.executemany(
                "INSERT INTO chunks (set_id, doc_id, seq, start, \"end\", raw_start, raw_end, page, heading, body, "
                "prefix, tokens) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [(set_id, doc_id, c["seq"], c["start"], c["end"], c["raw_start"], c["raw_end"], c["page"],
                  c["heading"], c["body"], c["prefix"], c["tokens"]) for c in chunks])
            connection.execute(
                "INSERT INTO chunk_set_documents (set_id, doc_id, chunk_count, chars_per_token, cut_digest, built_at) "
                "VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(set_id, doc_id) DO UPDATE SET chunk_count = excluded.chunk_count, "
                "chars_per_token = excluded.chars_per_token, cut_digest = excluded.cut_digest, "
                "built_at = excluded.built_at",
                (set_id, doc_id, len(chunks), chars_per_token, cut_digest, now))
        self.writer.write(store)

    def chunks(self, set_id: int, doc_ids: list[int] | None = None) -> list[dict]:
        where, params = "WHERE c.set_id = ?", [set_id]
        if doc_ids is not None:
            where += f" AND c.doc_id IN ({', '.join('?' * len(doc_ids))})"
            params += doc_ids
        rows = self._read(f"SELECT c.id, c.doc_id, d.filename, c.seq, c.start, c.\"end\", c.raw_start, c.raw_end, "
                          f"c.page, c.heading, "
                          f"c.body, c.prefix, c.tokens FROM chunks c JOIN documents d ON d.id = c.doc_id "
                          f"{where} ORDER BY c.doc_id, c.seq", tuple(params))
        return [dict(row) for row in rows]

    # Eval sets --------------------------------------------------------------

    def create_eval_set(self, name: str, generator: dict | None, options: dict,
                        documents: list[tuple[int, str]]) -> int:
        """A new set and its corpus: [(doc_id, 'source' | 'distractor')]."""
        now = config.utc_now()

        def insert(connection) -> int:
            set_id = connection.execute(
                "INSERT INTO eval_sets (name, generator, options, created_at) VALUES (?, ?, ?, ?)",
                (name, json.dumps(generator) if generator else None, json.dumps(options), now)).lastrowid
            connection.executemany("INSERT INTO eval_set_documents (set_id, doc_id, role) VALUES (?, ?, ?)",
                                   [(set_id, doc_id, role) for doc_id, role in documents])
            return set_id

        return self.writer.write(insert)

    def eval_sets(self) -> list[dict]:
        """Every set with its question counts, newest first."""
        rows = self._read(
            "SELECT s.id, s.name, s.generator, s.options, s.created_at, "
            "COUNT(q.id) AS total, "
            "COALESCE(SUM(q.status = 'rejected'), 0) AS rejected, "
            "COALESCE(SUM(q.status != 'rejected' AND q.split = 'train'), 0) AS train, "
            "COALESCE(SUM(q.status != 'rejected' AND q.split = 'test'), 0) AS test "
            "FROM eval_sets s LEFT JOIN eval_questions q ON q.set_id = s.id "
            "GROUP BY s.id ORDER BY s.created_at DESC, s.id DESC")
        return [self._eval_set(row) for row in rows]

    def eval_set(self, set_id: int) -> dict | None:
        return next((s for s in self.eval_sets() if s["id"] == set_id), None)

    @staticmethod
    def _eval_set(row) -> dict:
        found = dict(row)
        found["generator"] = json.loads(found["generator"]) if found["generator"] else None
        found["options"] = json.loads(found["options"])
        return found

    def last_score(self, set_id: int) -> dict | None:
        row = self._one("SELECT score, created_at FROM eval_scores WHERE set_id = ?", (set_id,))
        return {**json.loads(row["score"]), "created_at": row["created_at"]} if row else None

    def store_score(self, set_id: int, score: dict) -> None:
        now, stored = config.utc_now(), json.dumps(score)
        self.writer.write(lambda connection: connection.execute(
            "INSERT OR REPLACE INTO eval_scores (set_id, score, created_at) VALUES (?, ?, ?)",
            (set_id, stored, now)))

    def delete_eval_set(self, set_id: int) -> None:
        self.writer.write(lambda connection: connection.execute("DELETE FROM eval_sets WHERE id = ?", (set_id,)))

    def eval_set_documents(self, set_id: int) -> dict[int, str]:
        """The stored corpus: doc_id -> role."""
        rows = self._read("SELECT doc_id, role FROM eval_set_documents WHERE set_id = ?", (set_id,))
        return {row["doc_id"]: row["role"] for row in rows}

    def set_eval_set_documents(self, set_id: int, documents: dict[int, str]) -> None:
        def replace(connection):
            connection.execute("DELETE FROM eval_set_documents WHERE set_id = ?", (set_id,))
            connection.executemany("INSERT INTO eval_set_documents (set_id, doc_id, role) VALUES (?, ?, ?)",
                                   [(set_id, doc_id, role) for doc_id, role in documents.items()])
        self.writer.write(replace)

    @staticmethod
    def _insert_question(connection, set_id: int, question: dict, now: str) -> int:
        question_id = connection.execute(
            "INSERT INTO eval_questions (set_id, kind, question, answer, previous, split, status, reject_code, "
            "model, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (set_id, question["kind"], question["question"], question.get("answer", ""),
             json.dumps(question["previous"]) if question.get("previous") else None, question["split"],
             question["status"], question.get("reject_code"), question.get("model"), now, now)).lastrowid
        Repo._insert_evidence(connection, question_id, question["evidence"])
        return question_id

    @staticmethod
    def _insert_evidence(connection, question_id: int, evidence: list[dict]) -> None:
        connection.executemany(
            "INSERT INTO eval_evidence (question_id, seq, doc_id, quote, raw_start, raw_end, page) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            [(question_id, seq, e["doc_id"], e["quote"], e.get("raw_start"), e.get("raw_end"), e.get("page"))
             for seq, e in enumerate(evidence, 1)])

    def add_eval_questions(self, set_id: int, questions: list[dict]) -> list[int]:
        """Stores questions with their evidence, in one transaction."""
        now = config.utc_now()
        return self.writer.write(lambda connection: [self._insert_question(connection, set_id, q, now)
                                                     for q in questions])

    def update_eval_question(self, question_id: int, question: dict) -> None:
        """Replaces a question's text, answer, kind, split, status and evidence."""
        now = config.utc_now()

        def update(connection):
            connection.execute(
                "UPDATE eval_questions SET kind = ?, question = ?, answer = ?, previous = ?, split = ?, status = ?, "
                "reject_code = ?, updated_at = ? WHERE id = ?",
                (question["kind"], question["question"], question.get("answer", ""),
                 json.dumps(question["previous"]) if question.get("previous") else None, question["split"],
                 question["status"], question.get("reject_code"), now, question_id))
            connection.execute("DELETE FROM eval_evidence WHERE question_id = ?", (question_id,))
            self._insert_evidence(connection, question_id, question["evidence"])
        self.writer.write(update)

    def set_eval_splits(self, splits: dict[int, str]) -> None:
        now = config.utc_now()
        self.writer.write(lambda connection: connection.executemany(
            "UPDATE eval_questions SET split = ?, updated_at = ? WHERE id = ?",
            [(split, now, question_id) for question_id, split in splits.items()]))

    def delete_eval_question(self, question_id: int) -> None:
        self.writer.write(lambda connection: connection.execute(
            "DELETE FROM eval_questions WHERE id = ?", (question_id,)))

    def eval_questions(self, set_id: int | None = None, question_id: int | None = None) -> list[dict]:
        """Questions of a set (or one question), each with its evidence in order."""
        where, params = ("q.set_id = ?", (set_id,)) if question_id is None else ("q.id = ?", (question_id,))
        rows = self._read(f"SELECT q.id, q.set_id, q.kind, q.question, q.answer, q.previous, q.split, q.status, "
                          f"q.reject_code, q.model, q.created_at, q.updated_at FROM eval_questions q "
                          f"WHERE {where} ORDER BY q.id", params)
        questions = {row["id"]: {**dict(row), "previous": json.loads(row["previous"]) if row["previous"] else None,
                                 "evidence": []} for row in rows}
        if questions:
            evidence = self._read(
                f"SELECT e.question_id, e.doc_id, d.filename, e.quote, e.raw_start, e.raw_end, e.page "
                f"FROM eval_evidence e JOIN documents d ON d.id = e.doc_id "
                f"WHERE e.question_id IN ({', '.join('?' * len(questions))}) ORDER BY e.question_id, e.seq",
                tuple(questions))
            for row in evidence:
                found = dict(row)
                questions[found.pop("question_id")]["evidence"].append(found)
        return list(questions.values())

    # Experiments ------------------------------------------------------------

    def create_experiment(self, name: str, eval_set_id: int, base: dict, grid: dict, runs: list[dict],
                          judge: dict | None = None, condense: dict | None = None) -> int:
        """A sweep and its pending runs: [{config, changes, split}], in one transaction."""
        now = config.utc_now()

        def insert(connection) -> int:
            experiment_id = connection.execute(
                "INSERT INTO experiments (name, eval_set_id, base, grid, judge, condense, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (name, eval_set_id, json.dumps(base), json.dumps(grid), json.dumps(judge) if judge else None,
                 json.dumps(condense) if condense is not None else None, now)).lastrowid
            Repo._insert_runs(connection, experiment_id, runs, 1)
            return experiment_id

        return self.writer.write(insert)

    @staticmethod
    def _insert_runs(connection, experiment_id: int, runs: list[dict], first_seq: int) -> list[int]:
        return [connection.execute(
            "INSERT INTO experiment_runs (experiment_id, seq, split, config, changes, status) "
            "VALUES (?, ?, ?, ?, ?, 'pending')",
            (experiment_id, seq, run["split"], json.dumps(run["config"]), json.dumps(run["changes"]))).lastrowid
            for seq, run in enumerate(runs, first_seq)]

    def add_experiment_runs(self, experiment_id: int, runs: list[dict]) -> list[int]:
        def insert(connection) -> list[int]:
            last = connection.execute("SELECT COALESCE(MAX(seq), 0) FROM experiment_runs WHERE experiment_id = ?",
                                      (experiment_id,)).fetchone()[0]
            return Repo._insert_runs(connection, experiment_id, runs, last + 1)

        return self.writer.write(insert)

    def experiments(self) -> list[dict]:
        """Every experiment with its run counts, newest first."""
        rows = self._read(
            "SELECT e.id, e.name, e.eval_set_id, s.name AS eval_set_name, e.base, e.grid, e.judge, e.condense, e.created_at, "
            "COUNT(r.id) AS runs, COALESCE(SUM(r.status = 'done'), 0) AS done, "
            "COALESCE(SUM(r.status = 'failed'), 0) AS failed "
            "FROM experiments e JOIN eval_sets s ON s.id = e.eval_set_id "
            "LEFT JOIN experiment_runs r ON r.experiment_id = e.id "
            "GROUP BY e.id ORDER BY e.created_at DESC, e.id DESC")
        return [{**dict(row), "base": json.loads(row["base"]), "grid": json.loads(row["grid"]),
                 "judge": json.loads(row["judge"]) if row["judge"] else None,
                 "condense": json.loads(row["condense"]) if row["condense"] else None} for row in rows]

    def experiment(self, experiment_id: int) -> dict | None:
        return next((e for e in self.experiments() if e["id"] == experiment_id), None)

    def delete_experiment(self, experiment_id: int) -> None:
        self.writer.write(lambda connection: connection.execute("DELETE FROM experiments WHERE id = ?",
                                                                (experiment_id,)))

    def experiment_runs(self, experiment_id: int, with_results: bool = False) -> list[dict]:
        """Runs in order; per-question `results` only when asked for (they are the bulk)."""
        rows = self._read(
            "SELECT id, experiment_id, seq, split, config, changes, status, error_code, summary, chunks, "
            f"started_at, finished_at{', results' if with_results else ''} FROM experiment_runs "
            "WHERE experiment_id = ? ORDER BY seq", (experiment_id,))
        runs = []
        for row in rows:
            run = dict(row)
            for field in ("config", "changes", "summary", "results"):
                if field in run:
                    run[field] = json.loads(run[field]) if run[field] else None
            runs.append(run)
        return runs

    def experiment_run(self, run_id: int) -> dict | None:
        row = self._one("SELECT experiment_id FROM experiment_runs WHERE id = ?", (run_id,))
        if row is None:
            return None
        return next(r for r in self.experiment_runs(row["experiment_id"]) if r["id"] == run_id)

    def finish_experiment_run(self, run_id: int, status: str, error_code: str | None = None,
                              summary: dict | None = None, results: list[dict] | None = None,
                              chunks: int | None = None, started_at: str | None = None) -> None:
        now = config.utc_now()
        self.writer.write(lambda connection: connection.execute(
            "UPDATE experiment_runs SET status = ?, error_code = ?, summary = ?, results = ?, chunks = ?, "
            "started_at = ?, finished_at = ? WHERE id = ?",
            (status, error_code, json.dumps(summary) if summary is not None else None,
             json.dumps(results) if results is not None else None, chunks, started_at, now, run_id)))

    # Rewritten follow-ups ---------------------------------------------------

    def rewrite(self, model: str, sha256: str) -> str | None:
        row = self._one("SELECT text FROM rewrites WHERE model = ? AND sha256 = ?", (model, sha256))
        return row["text"] if row else None

    def store_rewrite(self, model: str, sha256: str, text: str) -> None:
        now = config.utc_now()
        self.writer.write(lambda connection: connection.execute(
            "INSERT OR REPLACE INTO rewrites (model, sha256, text, created_at) VALUES (?, ?, ?, ?)",
            (model, sha256, text, now)))

    # Summaries --------------------------------------------------------------

    def store_summary(self, doc_id: int, model: str, summary: str) -> None:
        now = config.utc_now()
        self.writer.write(lambda connection: connection.execute(
            "INSERT INTO document_summaries (doc_id, model, summary, created_at) VALUES (?, ?, ?, ?) "
            "ON CONFLICT(doc_id, model) DO UPDATE SET summary = excluded.summary, created_at = excluded.created_at",
            (doc_id, model, summary, now)))

    def document_summaries(self, with_details: bool = False) -> dict:
        """doc_id -> the newest summary (or {summary, model, created_at} with details)."""
        rows = self._read("SELECT doc_id, model, summary, created_at FROM document_summaries "
                          "ORDER BY created_at, rowid")
        found = {}
        for row in rows:          # newest last, so it wins
            found[row["doc_id"]] = dict(row) if with_details else row["summary"]
        return found

    # Conversations ----------------------------------------------------------

    _MESSAGE_JSON = ("citations", "sources", "closest", "meta")

    def create_conversation(self, title: str, config_: dict, label: str, doc_ids: list[int] | None) -> int:
        now = config.utc_now()
        return self.writer.write(lambda connection: connection.execute(
            "INSERT INTO conversations (title, config, label, doc_ids, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
            (title, json.dumps(config_), label, json.dumps(doc_ids) if doc_ids is not None else None, now, now)).lastrowid)

    @staticmethod
    def _conversation(row) -> dict:
        found = dict(row)
        found["config"] = json.loads(found["config"])
        found["doc_ids"] = json.loads(found["doc_ids"]) if found["doc_ids"] else None
        return found

    def conversations(self, query: str | None = None) -> list[dict]:
        """Newest activity first; `query` matches the title or any message text."""
        where, params = "", ()
        if query:
            # Escaped, so % and _ match themselves rather than "anything".
            escaped = query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            like = f"%{escaped}%"
            where = ("WHERE c.title LIKE ? ESCAPE '\\' OR EXISTS (SELECT 1 FROM messages m "
                     "WHERE m.conversation_id = c.id AND m.text LIKE ? ESCAPE '\\')")
            params = (like, like)
        rows = self._read(f"SELECT c.*, (SELECT COUNT(*) FROM messages m WHERE m.conversation_id = c.id) AS messages "
                          f"FROM conversations c {where} ORDER BY c.updated_at DESC, c.id DESC", params)
        return [self._conversation(row) for row in rows]

    def conversation(self, conversation_id: int) -> dict | None:
        row = self._one("SELECT c.*, (SELECT COUNT(*) FROM messages m WHERE m.conversation_id = c.id) AS messages "
                        "FROM conversations c WHERE c.id = ?", (conversation_id,))
        return self._conversation(row) if row else None

    def update_conversation(self, conversation_id: int, **fields) -> None:
        """Any of title, config, label, doc_ids."""
        encoded = {k: (json.dumps(v) if k in ("config", "doc_ids") and v is not None else v) for k, v in fields.items()}
        sets = ", ".join(f"{k} = ?" for k in encoded)
        self.writer.write(lambda connection: connection.execute(
            f"UPDATE conversations SET {sets}, updated_at = ? WHERE id = ?",
            (*encoded.values(), config.utc_now(), conversation_id)))

    def delete_conversation(self, conversation_id: int) -> None:
        self.writer.write(lambda connection: connection.execute("DELETE FROM conversations WHERE id = ?",
                                                                (conversation_id,)))

    def add_message(self, conversation_id: int, role: str, text: str, **fields) -> int:
        """Appends a message; `fields` are any of status, standalone, error_code and the JSON columns."""
        now = config.utc_now()
        columns = {k: (json.dumps(v) if k in self._MESSAGE_JSON and v is not None else v) for k, v in fields.items()}

        def insert(connection) -> int:
            seq = connection.execute("SELECT COALESCE(MAX(seq), 0) + 1 FROM messages WHERE conversation_id = ?",
                                     (conversation_id,)).fetchone()[0]
            names = ["conversation_id", "seq", "role", "text", "created_at", *columns]
            message_id = connection.execute(
                f"INSERT INTO messages ({', '.join(names)}) VALUES ({', '.join('?' * len(names))})",
                (conversation_id, seq, role, text, now, *columns.values())).lastrowid
            connection.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (now, conversation_id))
            return message_id

        return self.writer.write(insert)

    def messages(self, conversation_id: int) -> list[dict]:
        rows = self._read("SELECT * FROM messages WHERE conversation_id = ? ORDER BY seq", (conversation_id,))
        found = []
        for row in rows:
            message = dict(row)
            for field in self._MESSAGE_JSON:
                message[field] = json.loads(message[field]) if message[field] else None
            found.append(message)
        return found

    # Settings ---------------------------------------------------------------

    def settings(self) -> dict[str, Any]:
        """Every known setting, stored or default."""
        rows = self._read("SELECT key, value FROM settings")
        return settings_schema.with_defaults({row["key"]: json.loads(row["value"]) for row in rows})

    def setting(self, key: str) -> Any:
        return self.settings()[key]

    def set_setting(self, key: str, value: Any) -> None:
        """Validates and stores one setting. Raises UnknownSetting / InvalidSetting."""
        settings_schema.validate(key, value)
        encoded = json.dumps(value)
        now = config.utc_now()
        self.writer.write(lambda connection: connection.execute(
            "INSERT INTO settings (key, value, updated_at) VALUES (?, ?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at",
            (key, encoded, now),
        ))

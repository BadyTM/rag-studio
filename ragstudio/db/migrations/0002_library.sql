-- The library: imported documents, their raw text and where each page sits in it.
--
-- raw_text is the extracted text exactly as pdfium returned it (pages joined by
-- a form feed). Every span stored anywhere in the app -- chunks, evidence,
-- citations -- is an offset into this text.

CREATE TABLE documents (
    id          INTEGER PRIMARY KEY,
    sha256      TEXT    NOT NULL UNIQUE,     -- of the file's bytes; duplicates are refused
    filename    TEXT    NOT NULL,            -- name as imported, for display
    stored_name TEXT    NOT NULL,            -- the copy under <home>/files
    kind        TEXT    NOT NULL CHECK (kind IN ('pdf', 'txt', 'md')),
    title       TEXT,                        -- from PDF metadata, if any
    language    TEXT,                        -- detected: 'cs', 'en' or NULL
    page_count  INTEGER NOT NULL,
    char_count  INTEGER NOT NULL,
    added_at    TEXT    NOT NULL
);

CREATE TABLE document_text (
    doc_id   INTEGER PRIMARY KEY REFERENCES documents(id) ON DELETE CASCADE,
    raw_text TEXT    NOT NULL
);

CREATE TABLE document_pages (
    doc_id    INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page_no   INTEGER NOT NULL,                -- 1-based
    raw_start INTEGER NOT NULL,                -- [raw_start, raw_end) in raw_text
    raw_end   INTEGER NOT NULL,
    width     REAL,                            -- PDF points; NULL for text files
    height    REAL,
    PRIMARY KEY (doc_id, page_no)
);

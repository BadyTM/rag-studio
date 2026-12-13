-- Which build of the embedding model found a document's semantic cuts.
--
-- A chunk set names the model, not its digest, so a set can be looked up with Ollama
-- off. A model pulled again under the same name gives other cuts: a document cut by
-- another digest is stale. NULL: not semantic, or cut before this was recorded.
ALTER TABLE chunk_set_documents ADD COLUMN cut_digest TEXT;

-- The cleaned text now decodes Symbol-font characters (core/text.py, SYMBOL_FONT),
-- so chunks cut from the old cleaned text are out of date. Chunk sets are a cache:
-- building an index again re-chunks, and only chunks whose text changed are embedded.

DELETE FROM chunk_sets;

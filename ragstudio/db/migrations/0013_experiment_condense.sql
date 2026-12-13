-- The follow-up rewriter of an experiment, fixed when it is made, like its judge:
-- a Models setting changed mid-sweep must not change what later runs search.
-- JSON {"slot": {backend, model} | null}; a null slot means each run's answer model
-- rewrites. NULL = made before this column, which reads the live setting as it did.
ALTER TABLE experiments ADD COLUMN condense TEXT;

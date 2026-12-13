-- Time estimates ask usage_log how fast each model has been (repo.call_latency,
-- repo.embed_throughput). The log only grows, one row per model call and embedding
-- batch, so those sums look rows up by model instead of reading the whole table.
CREATE INDEX usage_log_model ON usage_log (model, purpose);

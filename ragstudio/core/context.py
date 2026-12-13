"""Turning retrieved chunks into the numbered sources the model reads."""

# A source's header line, before its text. The model cites the number only;
# document name and page come from the chunk's raw span.
HEADER = "[{n}] {filename}, page {page}"


def _merge(chunks: list[dict]) -> list[dict]:
    """Joins chunks of one document that overlap or touch, in document order."""
    merged: list[dict] = []
    for chunk in sorted(chunks, key=lambda c: (c["doc_id"], c["start"])):
        last = merged[-1] if merged else None
        if last and last["doc_id"] == chunk["doc_id"] and chunk["start"] <= last["end"] + 2:
            overlap = max(0, last["end"] - chunk["start"])
            gap = "" if overlap or chunk["start"] == last["end"] else "\n"
            if chunk["end"] > last["end"]:
                last["body"] += gap + chunk["body"][overlap:]
                last["end"], last["raw_end"] = chunk["end"], max(last["raw_end"], chunk["raw_end"])
            last["chunk_ids"].append(chunk["id"])
            last["score"] = max(last["score"], chunk["score"])
        else:
            merged.append({**chunk, "chunk_ids": [chunk["id"]]})
    return merged


def _edges(sources: list[dict]) -> list[dict]:
    """Best first and last, weakest in the middle: models read the ends of a long context best."""
    front, back = [], []
    for position, source in enumerate(sources):
        (front if position % 2 == 0 else back).append(source)
    return front + back[::-1]


def assemble(chunks: list[dict], params: dict) -> tuple[list[dict], str]:
    """(sources, context text). `chunks` carry a `score` and their document's
    `tokens_per_char`, and are best first.

    Sources are added best first while they fit `max_tokens`, then put in the
    configured order and numbered 1..n in that order.
    """
    candidates = _merge(chunks) if params["merge_adjacent"] else [{**c, "chunk_ids": [c["id"]]} for c in chunks]
    candidates.sort(key=lambda c: -c["score"])
    chosen, used = [], 0
    for source in candidates:
        cost = round(len(source["body"]) * source.get("tokens_per_char", 1 / 3.5)) + 15   # + header
        if used + cost > params["max_tokens"]:
            continue
        chosen.append(source)
        used += cost
    if params["order"] == "document":
        # by name for the reader; the id keeps two files of the same name apart
        chosen.sort(key=lambda c: (c["filename"], c["doc_id"], c["start"]))
    elif params["order"] == "edges":
        chosen = _edges(chosen)
    blocks = []
    for n, source in enumerate(chosen, 1):
        source["n"] = n
        header = HEADER.format(n=n, filename=source["filename"], page=source["page"])
        if source.get("heading"):
            header += f" — {source['heading']}"
        blocks.append(f"{header}\n{source['body']}")
    return chosen, "\n\n".join(blocks)

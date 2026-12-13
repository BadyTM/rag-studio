"""Embeddings: every call goes through this package.

`cache.embed` is the way in: it returns vectors for texts, embedding only
those the cache has never seen for that exact model.
"""


class EmbedError(Exception):
    """An embedding call that failed. `code` is translated by the frontend."""

    def __init__(self, code: str, **params):
        super().__init__(code)
        self.code = code
        self.params = params


# Instructions some models expect in front of a query or a document, by model
# family (the name before the tag). bge-m3 needs none.
PREFIXES = {
    "nomic-embed-text": ("search_query: ", "search_document: "),
    "mxbai-embed-large": ("Represent this sentence for searching relevant passages: ", ""),
    "snowflake-arctic-embed": ("Represent this sentence for searching relevant passages: ", ""),
    "snowflake-arctic-embed2": ("query: ", ""),
    "qwen3-embedding": ("Instruct: Given a question, retrieve passages that answer it\nQuery: ", ""),
    "embeddinggemma": ("task: search result | query: ", "title: none | text: "),
}


def prefixes(model: str) -> tuple[str, str]:
    """(query prefix, document prefix) for a model."""
    return PREFIXES.get(model.split(":")[0].split("/")[-1], ("", ""))

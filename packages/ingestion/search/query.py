import json

from lancedb.rerankers import RRFReranker
from packages.clients.azure.embeddings import embed
from packages.ingestion.search.index import get_db

_reranker = RRFReranker()


def _to_results(rows) -> list[dict]:
    """Return each match's original record exactly as it was fed in, nothing else."""
    return [json.loads(row["payload"]) for row in rows]


def search_bm25(query: str, dataset: str | None = None, limit: int = 10) -> list[dict]:
    """Keyword search via BM25 full-text index."""
    db = get_db()
    tables = [dataset] if dataset else db.table_names()
    hits = []
    for name in tables:
        table = db.open_table(name)
        hits += table.search(query, query_type="fts").limit(limit).to_list()
    return _to_results(hits)[:limit]


def search_dense(query: str, dataset: str | None = None, limit: int = 10) -> list[dict]:
    """Semantic search via dense embedding similarity."""
    db = get_db()
    tables = [dataset] if dataset else db.table_names()
    vector = embed(query)
    hits = []
    for name in tables:
        table = db.open_table(name)
        hits += table.search(vector).limit(limit).to_list()
    return _to_results(hits)[:limit]


def search_hybrid(query: str, dataset: str | None = None, limit: int = 10) -> list[dict]:
    """Hybrid search: BM25 + dense, fused via Reciprocal Rank Fusion."""
    db = get_db()
    tables = [dataset] if dataset else db.table_names()
    vector = embed(query)
    hits = []
    for name in tables:
        table = db.open_table(name)
        hits += (
            table.search(query_type="hybrid")
            .vector(vector)
            .text(query)
            .rerank(reranker=_reranker)
            .limit(limit)
            .to_list()
        )
    return _to_results(hits)[:limit]

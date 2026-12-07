import json
from pathlib import Path

import lancedb
from lancedb.index import FTS

from packages.clients.huggingface.embeddings import embed_batch

DATASETS_DIR = Path(__file__).resolve().parents[1] / "datasets"
DB_DIR = Path(__file__).resolve().parents[3] / "storage" / "ingestion"

TEXT_FIELDS = {
    "articles": [
        "title", "slug", "summary", "content", "author", "category", "tags",
        "coverImageUrl", "status", "publishedAt", "createdAt", "updatedAt",
    ],
    "books": ["title", "author", "genre", "tags"],
    "flights": [
        "flight_number", "airline", "operated_by", "origin", "destination",
        "departure_time", "arrival_time", "layovers", "aircraft", "status",
    ],
    "news": [
        "headline", "summary", "body", "category", "subcategory", "tags",
        "published_at", "updated_at", "source", "author", "url", "image_url",
        "image_caption", "image_credit", "language", "country", "status",
    ],
    "papers": ["title", "abstract", "authors", "keywords", "publication"],
    "products": [
        "sku", "name", "brand", "category", "currency", "availability",
        "images", "created_at", "updated_at",
    ],
    "reports": [
        "title", "type", "status", "createdAt", "author", "period",
        "department", "summary", "metrics", "sections", "tags", "dataSource",
    ],
    "restaurants": [
        "name", "description", "url", "cuisines", "isPureVeg", "dishes", "address",
    ],
}

ID_FIELDS = {
    "flights": "flight_number",
    "papers": "paper_id",
}


def get_db() -> lancedb.DBConnection:
    """Connect to (creating if needed) the local LanceDB directory."""
    return lancedb.connect(str(DB_DIR))


class SearchIndexer:
    """Builds LanceDB tables (BM25 + dense vector) from the datasets/ JSON files."""

    @staticmethod
    def _as_text(value) -> str:
        """Flatten a field value (str, list, dict, scalar) into plain text."""
        if value is None:
            return ""
        if isinstance(value, str):
            return value
        if isinstance(value, (list, tuple)):
            return " ".join(SearchIndexer._as_text(v) for v in value)
        if isinstance(value, dict):
            return " ".join(SearchIndexer._as_text(v) for v in value.values())
        return str(value)

    @staticmethod
    def dataset_names() -> list[str]:
        """All dataset stems available under datasets/."""
        return sorted(p.stem for p in DATASETS_DIR.glob("*.json"))

    @staticmethod
    def load_dataset(name: str) -> list[dict]:
        """Load a knowledge_base JSON file by stem name (e.g. 'books')."""
        path = DATASETS_DIR / f"{name}.json"
        with path.open(encoding="utf-8-sig") as f:
            return json.load(f)

    @classmethod
    def to_records(cls, name: str, rows: list[dict]) -> list[dict]:
        """Convert raw dataset rows into LanceDB rows: id, type, text, payload."""
        id_field = ID_FIELDS.get(name, "id")
        text_fields = TEXT_FIELDS.get(name, list(rows[0].keys()) if rows else [])
        records = []
        for row in rows:
            text = " ".join(cls._as_text(row.get(field)) for field in text_fields).strip()
            records.append(
                {
                    "id": str(row.get(id_field, "")),
                    "type": name,
                    "text": text,
                    "payload": json.dumps(row, ensure_ascii=False),
                }
            )
        return records

    def build_table(self, db: lancedb.DBConnection, name: str) -> None:
        """Build/overwrite the LanceDB table for one dataset: text, vector, BM25 index."""
        rows = self.load_dataset(name)
        records = self.to_records(name, rows)
        if not records:
            return

        vectors = embed_batch([r["text"] for r in records])
        for record, vector in zip(records, vectors):
            record["vector"] = vector

        table = db.create_table(name, data=records, mode="overwrite")
        table.create_index("text", config=FTS(), replace=True)

    def build_all(self) -> None:
        """Build a LanceDB table (BM25 + dense vector) for every dataset in datasets/."""
        db = get_db()
        for name in self.dataset_names():
            self.build_table(db, name)


def run_index() -> None:
    """Entry point: rebuild every dataset's LanceDB table from datasets/."""
    SearchIndexer().build_all()

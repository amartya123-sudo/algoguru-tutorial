from pathlib import Path
from typing import Any
import pypdf


def resolve_data_dir() -> Path:
    for candidate in (
        Path("app/project_data/hybrid_rag"),
        Path("tutorials/hybrid_rag/data"),
        Path("data"),
        Path("/app/app/project_data/hybrid_rag"),
    ):
        if (candidate / "docs").exists():
            return candidate
    if "__file__" in globals():
        return Path(__file__).resolve().parent.parent / "data"
    return Path("/app/app/project_data/hybrid_rag")


DATA_DIR = resolve_data_dir()


def ingest_corpus(data_dir: str | Path | None = None) -> list[dict[str, Any]]:
    """Load Markdown files from docs/*.md and paginated PDF files via pypdf.

    Each returned record must contain:
      - doc_id (str): file stem (e.g. 'auth_architecture', 'architecture_guide')
      - source_type (str): 'markdown' or 'pdf'
      - category (str): metadata category parsed from frontmatter or page header
      - page (int): 1-indexed page number (1 for markdown, 1..N for PDF)
      - text (str): cleaned document or page text
    """
    # TODO: Implement multi-format Markdown + PDF ingestion sorted by (doc_id, page).
    raise NotImplementedError("Implement ingest_corpus")


if __name__ == "__main__":
    records = ingest_corpus(DATA_DIR)
    print(f"Ingested {len(records)} document records.")
    for rec in records[:3]:
        print(rec["doc_id"], rec["source_type"], rec["category"], f"p{rec['page']}")

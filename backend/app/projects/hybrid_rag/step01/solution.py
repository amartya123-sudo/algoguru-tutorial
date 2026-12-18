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


def _parse_markdown_frontmatter(raw_text: str) -> tuple[str, str]:
    category = "general"
    body = raw_text.strip()
    if raw_text.startswith("---"):
        parts = raw_text.split("---", 2)
        if len(parts) == 3:
            for line in parts[1].splitlines():
                if line.strip().lower().startswith("category:"):
                    category = line.split(":", 1)[1].strip().lower()
            body = parts[2].strip()
    return category, body


def _parse_pdf_category(page_text: str, default: str = "architecture") -> str:
    for line in page_text.splitlines():
        if line.strip().lower().startswith("category:"):
            return line.split(":", 1)[1].strip().lower()
    return default


def ingest_corpus(data_dir: str | Path | None = None) -> list[dict[str, Any]]:
    """Load Markdown files from docs/*.md and paginated PDF files via pypdf.

    Each returned record must contain:
      - doc_id (str): file stem (e.g. 'auth_architecture', 'architecture_guide')
      - source_type (str): 'markdown' or 'pdf'
      - category (str): metadata category parsed from frontmatter or page header
      - page (int): 1-indexed page number (1 for markdown, 1..N for PDF)
      - text (str): cleaned document or page text
    """
    base_dir = Path(data_dir) if data_dir is not None else DATA_DIR
    records: list[dict[str, Any]] = []

    docs_dir = base_dir / "docs"
    if docs_dir.exists():
        for md_path in sorted(docs_dir.glob("*.md")):
            raw = md_path.read_text(encoding="utf-8")
            category, body = _parse_markdown_frontmatter(raw)
            if body:
                records.append(
                    {
                        "doc_id": md_path.stem,
                        "source_type": "markdown",
                        "category": category,
                        "page": 1,
                        "text": body,
                    }
                )

    for pdf_path in sorted(base_dir.rglob("*.pdf")):
        reader = pypdf.PdfReader(str(pdf_path))
        for page_num, page_obj in enumerate(reader.pages, start=1):
            page_text = (page_obj.extract_text() or "").strip()
            if page_text:
                records.append(
                    {
                        "doc_id": pdf_path.stem,
                        "source_type": "pdf",
                        "category": _parse_pdf_category(page_text),
                        "page": page_num,
                        "text": page_text,
                    }
                )

    records.sort(key=lambda item: (item["doc_id"], item["page"]))
    return records


if __name__ == "__main__":
    records = ingest_corpus(DATA_DIR)
    doc_ids = {r["doc_id"] for r in records}
    assert "auth_architecture" in doc_ids
    assert "architecture_guide" in doc_ids
    assert len([r for r in records if r["doc_id"] == "architecture_guide"]) >= 3
    print(f"Ingested {len(records)} document records across {len(doc_ids)} documents.")

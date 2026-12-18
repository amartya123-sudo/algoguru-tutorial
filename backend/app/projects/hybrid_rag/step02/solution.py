from typing import Any


def split_markdown_sections(text: str) -> list[tuple[str, str]]:
    """Split text into (section_title, section_body) tuples along Markdown headings."""
    sections: list[tuple[str, str]] = []
    current_title = "Overview"
    buffer: list[str] = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#"):
            body = " ".join(buffer).strip()
            if body:
                sections.append((current_title, body))
                buffer = []
            current_title = line.lstrip("#").strip() or "Overview"
        elif line.lower().startswith("category:"):
            continue
        else:
            buffer.append(line)

    tail = " ".join(buffer).strip()
    if tail:
        sections.append((current_title, tail))
    return sections


def chunk_documents(
    documents: list[dict[str, Any]],
    chunk_size: int = 60,
    overlap: int = 12,
) -> list[dict[str, Any]]:
    """Split documents into structure-aware overlapping word windows.

    Must validate 0 <= overlap < chunk_size (raising ValueError otherwise) and
    return chunk dicts with keys:
      doc_id, chunk_id, category, page, section, word_count, text
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")

    stride = chunk_size - overlap
    chunks: list[dict[str, Any]] = []

    for doc in documents:
        doc_id = str(doc["doc_id"])
        category = str(doc.get("category", "general"))
        page = int(doc.get("page", 1))
        local_idx = 0

        for section_title, body in split_markdown_sections(str(doc.get("text", ""))):
            words = body.split()
            if not words:
                continue
            start = 0
            while start < len(words):
                end = min(start + chunk_size, len(words))
                window = words[start:end]
                chunks.append(
                    {
                        "doc_id": doc_id,
                        "chunk_id": f"{doc_id}_p{page}_c{local_idx}",
                        "category": category,
                        "page": page,
                        "section": section_title,
                        "word_count": len(window),
                        "text": " ".join(window),
                    }
                )
                local_idx += 1
                if end == len(words):
                    break
                start += stride

    return chunks


if __name__ == "__main__":
    sample_docs = [
        {
            "doc_id": "auth_architecture",
            "category": "security",
            "page": 1,
            "text": "## Signing\n" + " ".join(f"w{i}" for i in range(85)) + "\n## Rotation\nshort section text",
        }
    ]
    chunks = chunk_documents(sample_docs, chunk_size=50, overlap=10)
    assert len(chunks) == 3
    assert chunks[0]["section"] == "Signing" and chunks[2]["section"] == "Rotation"
    assert chunks[0]["text"].split()[-10:] == chunks[1]["text"].split()[:10]
    print(f"Produced {len(chunks)} chunks cleanly.")

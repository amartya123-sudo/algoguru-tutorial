from typing import Any


def split_markdown_sections(text: str) -> list[tuple[str, str]]:
    """Split text into (section_title, section_body) tuples along Markdown headings."""
    # TODO: Detect headings starting with '#', strip metadata lines like 'Category: ...',
    # and group body text under its section heading (defaulting to 'Overview').
    raise NotImplementedError("Implement split_markdown_sections")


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
    # TODO: Chunk each section independently using stride = chunk_size - overlap
    # and assign globally unique chunk_ids like f"{doc_id}_p{page}_c{idx}".
    raise NotImplementedError("Implement chunk_documents")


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
    print(f"Produced {len(chunks)} chunks")
    for ch in chunks:
        print(ch["chunk_id"], ch["section"], ch["word_count"])

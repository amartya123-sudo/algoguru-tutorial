from typing import Any


def assemble_cited_context(
    ranked_chunks: list[dict[str, Any]],
    max_words: int = 180,
) -> dict[str, Any]:
    """Deduplicate ranked chunks and pack formatted [doc_id#chunk_id] citations within max_words.

    Format each selected block as:
      f"[{doc_id}#{chunk_id}] ({section}) {text}"

    Return:
      {
        "context": str,
        "citations": [{"doc_id": ..., "chunk_id": ..., "section": ..., "page": ...}],
        "used_words": int,
        "max_words": int,
        "dropped_count": int,
      }
    """
    # TODO: Validate max_words >= 0, skip duplicate chunk_id or exact duplicate texts,
    # enforce strict total word count <= max_words, and return cited context payload.
    raise NotImplementedError("Implement assemble_cited_context")


if __name__ == "__main__":
    chunks = [
        {"doc_id": "auth", "chunk_id": "auth_c0", "section": "Signing", "page": 1, "text": "Tokens use RS256 with 900s TTL."},
        {"doc_id": "auth", "chunk_id": "auth_c0", "section": "Signing", "page": 1, "text": "Tokens use RS256 with 900s TTL."},
        {"doc_id": "vec", "chunk_id": "vec_c0", "section": "HNSW", "page": 1, "text": "HNSW uses M=32 and ef_search=128."},
    ]
    print(assemble_cited_context(chunks, max_words=25))

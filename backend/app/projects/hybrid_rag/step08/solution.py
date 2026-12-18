from typing import Any


def assemble_cited_context(
    ranked_chunks: list[dict[str, Any]],
    max_words: int = 180,
) -> dict[str, Any]:
    """Deduplicate ranked chunks and pack formatted [doc_id#chunk_id] citations within max_words."""
    if max_words < 0:
        raise ValueError("max_words must be non-negative")

    unique_chunks: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_texts: set[str] = set()

    for chunk in ranked_chunks:
        cid = str(chunk["chunk_id"])
        norm_text = " ".join(str(chunk.get("text", "")).split())
        if not norm_text or cid in seen_ids or norm_text in seen_texts:
            continue
        seen_ids.add(cid)
        seen_texts.add(norm_text)
        unique_chunks.append({**chunk, "text": norm_text})

    blocks: list[str] = []
    citations: list[dict[str, Any]] = []
    used_words = 0

    for chunk in unique_chunks:
        doc_id = str(chunk["doc_id"])
        chunk_id = str(chunk["chunk_id"])
        section = str(chunk.get("section", "General"))
        page = int(chunk.get("page", 1))
        prefix = f"[{doc_id}#{chunk_id}] ({section})"
        prefix_words = prefix.split()
        text_words = chunk["text"].split()
        block_word_count = len(prefix_words) + len(text_words)

        if used_words + block_word_count <= max_words:
            blocks.append(f"{prefix} {chunk['text']}")
            citations.append(
                {
                    "doc_id": doc_id,
                    "chunk_id": chunk_id,
                    "section": section,
                    "page": page,
                }
            )
            used_words += block_word_count
        elif not blocks and max_words > len(prefix_words):
            allowed_text_words = max_words - len(prefix_words)
            truncated = " ".join(text_words[:allowed_text_words])
            blocks.append(f"{prefix} {truncated}")
            citations.append(
                {
                    "doc_id": doc_id,
                    "chunk_id": chunk_id,
                    "section": section,
                    "page": page,
                }
            )
            used_words += len(prefix_words) + allowed_text_words
            break
        else:
            break

    return {
        "context": "\n\n".join(blocks),
        "citations": citations,
        "used_words": used_words,
        "max_words": max_words,
        "dropped_count": len(unique_chunks) - len(citations),
    }


if __name__ == "__main__":
    chunks = [
        {"doc_id": "auth", "chunk_id": "auth_c0", "section": "Signing", "page": 1, "text": "Tokens use RS256 with 900s TTL."},
        {"doc_id": "auth", "chunk_id": "auth_c0", "section": "Signing", "page": 1, "text": "Tokens use RS256 with 900s TTL."},
        {"doc_id": "vec", "chunk_id": "vec_c0", "section": "HNSW", "page": 1, "text": "HNSW uses M=32 and ef_search=128."},
    ]
    res = assemble_cited_context(chunks, max_words=25)
    assert len(res["citations"]) == 2
    assert res["used_words"] <= 25
    assert "[auth#auth_c0]" in res["context"]
    print("Assembled:", res)

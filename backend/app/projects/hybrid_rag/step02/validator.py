def validate(namespace):
    split_markdown_sections = namespace.get("split_markdown_sections")
    chunk_documents = namespace.get("chunk_documents")
    assert callable(split_markdown_sections), "Define 'split_markdown_sections'."
    assert callable(chunk_documents), "Define 'chunk_documents'."
    try:
        docs = [
            {
                "doc_id": "doc_a",
                "category": "security",
                "page": 1,
                "text": "## Section One\n" + " ".join(f"a{i}" for i in range(70)) + "\n## Section Two\n" + " ".join(f"b{i}" for i in range(15)),
            },
            {
                "doc_id": "doc_a",
                "category": "security",
                "page": 2,
                "text": "## Page Two\n" + " ".join(f"c{i}" for i in range(25)),
            },
        ]
        chunks = chunk_documents(docs, chunk_size=40, overlap=10)
        assert len(chunks) == 4, f"Expected 4 chunks across sections and pages, got {len(chunks)}"

        ids = [c["chunk_id"] for c in chunks]
        assert len(ids) == len(set(ids)), "All chunk_id values must be globally unique."

        for c in chunks:
            for key in ("doc_id", "chunk_id", "category", "page", "section", "text"):
                assert key in c, f"Chunk missing key '{key}'"
            words = c["text"].split()
            assert 1 <= len(words) <= 40, f"Chunk exceeded chunk_size=40: {len(words)}"

        # Check overlap on Section One chunks (indices 0 and 1)
        w0 = chunks[0]["text"].split()
        w1 = chunks[1]["text"].split()
        assert w0[-10:] == w1[:10], "Consecutive chunks within a section must share overlap=10 words."

        # Check section boundary isolation
        assert chunks[1]["section"] == "Section One" and "b0" not in chunks[1]["text"], (
            "Chunks must not bleed across section boundaries."
        )
        assert chunks[2]["section"] == "Section Two" and "a69" not in chunks[2]["text"], (
            "Section Two chunk must start cleanly on its own section."
        )

        invalid_rejected = False
        try:
            chunk_documents(docs, chunk_size=20, overlap=20)
        except ValueError:
            invalid_rejected = True
        assert invalid_rejected, "chunk_documents must raise ValueError when overlap >= chunk_size."
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"Chunker validation failed: {exc}") from exc
    return "Awesome! Structure-aware sliding-window chunking preserves sections and overlaps accurately."

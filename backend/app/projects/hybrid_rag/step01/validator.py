def validate(namespace):
    ingest_corpus = namespace.get("ingest_corpus")
    data_dir = namespace.get("DATA_DIR")
    assert callable(ingest_corpus), "Define a function named 'ingest_corpus'."
    try:
        records = ingest_corpus(data_dir)
        assert isinstance(records, list) and len(records) >= 7, (
            "ingest_corpus must return a list containing Markdown docs and PDF pages."
        )
        required_keys = {"doc_id", "category", "page", "text"}
        seen_pairs = set()
        for rec in records:
            assert isinstance(rec, dict), "Each ingested record must be a dict."
            missing = required_keys - set(rec.keys())
            assert not missing, f"Ingested record missing keys: {sorted(missing)}"
            assert isinstance(rec["page"], int) and rec["page"] >= 1, (
                "Record 'page' must be a 1-indexed integer."
            )
            assert isinstance(rec["text"], str) and len(rec["text"].strip()) > 20, (
                "Record 'text' must be a non-empty string."
            )
            pair = (rec["doc_id"], rec["page"])
            assert pair not in seen_pairs, f"Duplicate (doc_id, page) pair: {pair}"
            seen_pairs.add(pair)

        doc_ids = {r["doc_id"] for r in records}
        for expected_doc in (
            "auth_architecture",
            "vector_indexing",
            "incident_postmortem",
            "billing_tiers",
            "architecture_guide",
        ):
            assert expected_doc in doc_ids, f"Missing expected corpus document: {expected_doc}"

        pdf_pages = [r["page"] for r in records if r["doc_id"] == "architecture_guide"]
        assert pdf_pages == [1, 2, 3], (
            f"Expected 3 pages [1, 2, 3] from architecture_guide.pdf, got {pdf_pages}"
        )
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"Ingestion validation failed: {exc}") from exc
    return "Great job! Multi-format Markdown and PDF ingestion preserved all metadata cleanly."

import hashlib


def validate(namespace):
    BiTemporalStore = namespace.get("BiTemporalStore")
    open_isolated_db = namespace.get("open_isolated_db")
    data_dir = namespace.get("DATA_DIR")

    assert BiTemporalStore is not None, "Define class 'BiTemporalStore'."
    assert callable(open_isolated_db), "Define function 'open_isolated_db'."

    db_file = data_dir / "memory.db"
    before_hash = hashlib.sha256(db_file.read_bytes()).hexdigest()

    try:
        store = BiTemporalStore()
        tables = store.schema_tables()
        assert {"entities", "episodes", "edges", "supersession_log"}.issubset(tables), (
            f"Missing required schema tables, got {sorted(tables)}"
        )

        counts = store.counts()
        assert counts["episodes"] == 12, f"Expected 12 initial episodes, got {counts['episodes']}."
        assert counts["edges"] == 33, f"Expected 33 initial edges, got {counts['edges']}."
        assert counts["supersession_log"] == 8, f"Expected 8 supersession logs, got {counts['supersession_log']}."

        active_alice = store.get_edges(subject="Alice Chen", include_inactive=False)
        assert any(e["predicate"] == "office_city" and e["object"] == "San Francisco" for e in active_alice)
        assert not any(e["predicate"] == "office_city" and e["object"] == "New York" for e in active_alice)

        all_alice = store.get_edges(subject="Alice Chen", include_inactive=True)
        assert any(e["predicate"] == "office_city" and e["object"] == "New York" for e in all_alice)

        # Mutate cloned store and confirm fresh clone & disk fixture stay isolated
        store.insert_edge(
            {
                "id": "ep-iso-test:f1",
                "subject": "Bob Patel",
                "predicate": "has_skill",
                "object": "Go",
                "valid_at": "2025-06-20T00:00:00Z",
                "ingested_at": "2025-06-20T12:00:00Z",
                "episode_id": "ep-iso-test",
            }
        )
        assert store.counts()["edges"] == 34

        fresh = BiTemporalStore()
        assert fresh.counts()["edges"] == 33, "Isolated :memory: clone must not leak state between runs."

        empty_store = BiTemporalStore(":memory:")
        assert {"entities", "episodes", "edges", "supersession_log"}.issubset(empty_store.schema_tables())
        assert empty_store.counts()["edges"] == 0

        after_hash = hashlib.sha256(db_file.read_bytes()).hexdigest()
        assert before_hash == after_hash, "memory.db on disk must remain 100% immutable!"
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"BiTemporalStore validation failed: {exc}") from exc

    return "Step 3 complete! Isolated BiTemporalStore SQLite clone and schema verified."

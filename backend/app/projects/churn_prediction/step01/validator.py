def validate(namespace):
    load_snapshots = namespace.get("load_snapshots")
    temporal_split = namespace.get("temporal_split")
    assert callable(load_snapshots), "Define a function named 'load_snapshots'."
    assert callable(temporal_split), "Define a function named 'temporal_split'."

    try:
        records = load_snapshots()
        assert isinstance(records, list) and len(records) >= 900, "load_snapshots() must load all churn_snapshots.csv rows."
        sample = records[0]
        assert isinstance(sample.get("spend_30d"), float), "spend_30d must be cast to float."
        assert isinstance(sample.get("tenure_months"), int), "tenure_months must be cast to int."
        assert isinstance(sample.get("churned"), int), "churned must be cast to int."

        train, test = temporal_split(records, cutoff_month="2026-08")
        assert len(train) > 0 and len(test) > 0, "temporal_split must return non-empty train and test lists."
        assert len(train) + len(test) == len(records), "train + test must preserve all records."
        assert max(r["snapshot_month"] for r in train) < "2026-08", "Train split must strictly precede cutoff_month."
        assert min(r["snapshot_month"] for r in test) >= "2026-08", "Test split must be on or after cutoff_month."

        # Scrambled input must still yield chronologically separated outputs
        scrambled = list(reversed(records))
        train2, test2 = temporal_split(scrambled, cutoff_month="2026-06")
        assert max(r["snapshot_month"] for r in train2) < min(r["snapshot_month"] for r in test2), (
            "temporal_split must enforce time ordering regardless of input order."
        )

        empty_rejected = False
        try:
            temporal_split(records, cutoff_month="2025-01")
        except Exception:
            empty_rejected = True
        assert empty_rejected, "temporal_split must raise an error if a split is empty."
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"Temporal split validation failed: {exc}") from exc

    return "Great! Leakage-free temporal cohort splitting verified."

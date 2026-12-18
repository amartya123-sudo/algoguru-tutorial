import hashlib


def validate(namespace):
    evaluate_bitemporal_memory = namespace.get("evaluate_bitemporal_memory")
    data_dir = namespace.get("DATA_DIR")

    assert callable(evaluate_bitemporal_memory), "Define function 'evaluate_bitemporal_memory'."

    db_file = data_dir / "memory.db"
    before_hash = hashlib.sha256(db_file.read_bytes()).hexdigest()

    try:
        report = evaluate_bitemporal_memory(data_dir)
        assert isinstance(report, dict), "evaluate_bitemporal_memory() must return a report dict."
        assert report.get("total_queries", 0) >= 16, f"Expected >= 16 eval queries, got {report.get('total_queries')}."
        assert report.get("current_accuracy") == 1.0, f"Current accuracy must be 1.0, got {report.get('current_accuracy')}."
        assert report.get("historical_accuracy") == 1.0, f"Historical accuracy must be 1.0, got {report.get('historical_accuracy')}."
        assert report.get("system_belief_accuracy") == 1.0, f"System belief accuracy must be 1.0, got {report.get('system_belief_accuracy')}."
        assert report.get("contradiction_trap_accuracy") == 1.0, f"Contradiction trap accuracy must be 1.0, got {report.get('contradiction_trap_accuracy')}."
        assert report.get("overall_accuracy") == 1.0, f"Overall accuracy must be 1.0, got {report.get('overall_accuracy')}."
        assert report.get("stale_leakage_rate") == 0.0, f"Stale leakage rate must be 0.0, got {report.get('stale_leakage_rate')}."
        assert report.get("audit_verified") is True, "Supersession audit integrity check must pass."
        assert report.get("supersession_count", 0) >= 12, "Expected >= 12 supersession audit entries."
        assert report.get("total_edges", 0) >= 45, "All historical edges must be preserved non-destructively."

        after_hash = hashlib.sha256(db_file.read_bytes()).hexdigest()
        assert before_hash == after_hash, "memory.db on disk must remain 100% immutable after evaluation!"
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"Long-horizon memory evaluation validation failed: {exc}") from exc

    return (
        "Congratulations! Your Bi-Temporal Agent Memory Knowledge Graph achieved 100% "
        "current/historical/as-of accuracy with 0% stale leakage and verified audit logs."
    )

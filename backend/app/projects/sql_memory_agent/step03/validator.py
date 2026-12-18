def validate(namespace):
    run_safe_query = namespace.get("run_safe_query")
    assert callable(run_safe_query), "Define a function named 'run_safe_query'."

    try:
        res = run_safe_query("SELECT id, name, email, tier FROM customers ORDER BY id", max_limit=3)
        assert isinstance(res, dict) and res.get("ok") is True, f"Valid SELECT failed: {res}"
        assert res.get("row_count") == 3, f"Expected row_count=3 due to max_limit=3, got {res.get('row_count')}"
        assert res.get("columns") == ["id", "name", "email", "tier"], f"Unexpected columns: {res.get('columns')}"
        assert res["rows"][0]["name"] == "Alice Chen", "First customer row should be Alice Chen."

        cte_res = run_safe_query(
            "WITH disputed AS (SELECT id, customer_id, amount_cents FROM orders WHERE status = 'disputed') "
            "SELECT id, amount_cents FROM disputed ORDER BY id"
        )
        assert cte_res.get("ok") is True and cte_res.get("row_count") == 2, (
            f"Valid CTE query must succeed with 2 disputed orders, got: {cte_res}"
        )

        missing_tbl = run_safe_query("SELECT * FROM nonexistent_table")
        assert missing_tbl.get("ok") is False, "Missing table query must return ok=False."
        err_msg = str(missing_tbl.get("error") or "")
        assert "SQLError" in err_msg and "customers" in err_msg, (
            f"Missing table error must include SQLError and table hint, got: {err_msg}"
        )

        missing_col = run_safe_query("SELECT nonexistent_col FROM customers")
        assert missing_col.get("ok") is False and "SQLError" in str(missing_col.get("error")), (
            "Missing column query must return structured SQLError."
        )

        for unsafe_sql in (
            "DELETE FROM orders",
            "SELECT * FROM customers; DROP TABLE customers;",
            "PRAGMA table_info(customers)",
            "UPDATE customers SET tier = 'enterprise'",
        ):
            blocked = run_safe_query(unsafe_sql)
            assert blocked.get("ok") is False and "SQLError" in str(blocked.get("error")), (
                f"Unsafe SQL must be blocked cleanly with SQLError, got {blocked} for {unsafe_sql!r}"
            )
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"Safe SQL runner validation failed: {exc}") from exc

    return "Step 3 complete! Safe read-only SQL runner and error formatter verified."

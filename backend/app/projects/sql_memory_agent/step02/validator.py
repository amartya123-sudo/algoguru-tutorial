def validate(namespace):
    validate_readonly_sql = namespace.get("validate_readonly_sql")
    assert callable(validate_readonly_sql), "Define a function named 'validate_readonly_sql'."

    try:
        q1 = validate_readonly_sql("SELECT id, name FROM customers")
        assert q1.upper().endswith("LIMIT 50"), f"Expected auto-appended LIMIT 50, got: {q1}"

        q2 = validate_readonly_sql("SELECT id, item FROM orders LIMIT 10;")
        assert "LIMIT 10" in q2.upper() and not q2.strip().endswith(";"), (
            f"Expected preserved LIMIT 10 without trailing semicolon, got: {q2}"
        )

        q3 = validate_readonly_sql("SELECT id FROM orders LIMIT 500", max_limit=20)
        assert q3.upper().endswith("LIMIT 20"), f"Expected LIMIT capped to 20, got: {q3}"

        q4 = validate_readonly_sql(
            "WITH paid AS (SELECT id, customer_id FROM orders WHERE status = 'delete') SELECT * FROM paid"
        )
        assert q4.upper().endswith("LIMIT 50"), "CTE WITH queries with string literals must be allowed and capped."

        blocked_queries = [
            "",
            "SELECT * FROM customers; DROP TABLE customers;",
            "SELECT * FROM customers; SELECT * FROM orders",
            "INSERT INTO customers (id, name, email, tier, credit_balance) VALUES (99, 'x', 'x@y.com', 'pro', 0)",
            "UPDATE customers SET tier = 'enterprise' WHERE id = 2",
            "DELETE FROM orders WHERE id = 101",
            "DROP TABLE tickets",
            "ATTACH DATABASE '/tmp/pwn.db' AS pwn",
            "PRAGMA table_info(customers)",
            "WITH x AS (DELETE FROM orders RETURNING *) SELECT * FROM x",
            "SELECT * FROM customers -- ; DROP TABLE customers",
            "SELECT * FROM customers LIMIT 0",
        ]
        for bad_sql in blocked_queries:
            rejected = False
            try:
                validate_readonly_sql(bad_sql)
            except ValueError:
                rejected = True
            assert rejected, f"validate_readonly_sql() must reject unsafe/invalid SQL: {bad_sql!r}"
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"SQL validator check failed: {exc}") from exc

    return "Step 2 complete! Read-only SQL sandbox validator passed all safety checks."

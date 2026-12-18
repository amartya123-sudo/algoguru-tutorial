import sqlite3
import tempfile
from pathlib import Path


def validate(namespace):
    introspect_schema = namespace.get("introspect_schema")
    assert callable(introspect_schema), "Define a function named 'introspect_schema'."

    try:
        schema = introspect_schema()
        assert isinstance(schema, dict), "introspect_schema() must return a dict."

        expected_tables = {"customers", "orders", "tickets", "episodic_memory", "audit_logs"}
        assert expected_tables.issubset(schema.keys()), (
            f"Expected tables {sorted(expected_tables)}, got {sorted(schema.keys())}."
        )
        assert not any(t.startswith("sqlite_") for t in schema), (
            "Internal sqlite_* tables must be excluded from introspect_schema()."
        )

        for table in expected_tables:
            meta = schema[table]
            assert isinstance(meta, dict), f"Schema entry for '{table}' must be a dict."
            assert "columns" in meta and "foreign_keys" in meta, (
                f"Schema entry for '{table}' must include 'columns' and 'foreign_keys'."
            )

        cust_cols = {c["name"]: c for c in schema["customers"]["columns"]}
        for col_name in ("id", "name", "email", "tier", "credit_balance"):
            assert col_name in cust_cols, f"customers missing column '{col_name}'."
        assert cust_cols["id"]["primary_key"] is True, "customers.id must have primary_key=True."

        orders_fks = schema["orders"]["foreign_keys"]
        assert any(
            fk.get("column") == "customer_id"
            and fk.get("references_table") == "customers"
            and fk.get("references_column") == "id"
            for fk in orders_fks
        ), f"orders must declare foreign key customer_id -> customers(id), got {orders_fks}."

        # Verify dynamic introspection on a custom temporary database
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_db = Path(tmpdir) / "custom.db"
            conn = sqlite3.connect(str(tmp_db))
            conn.execute("CREATE TABLE teams (id INTEGER PRIMARY KEY, slug TEXT NOT NULL)")
            conn.execute(
                "CREATE TABLE members (id INTEGER PRIMARY KEY, team_id INTEGER NOT NULL, FOREIGN KEY (team_id) REFERENCES teams(id))"
            )
            conn.commit()
            conn.close()

            custom_schema = introspect_schema(tmp_db)
            assert set(custom_schema.keys()) == {"teams", "members"}, (
                "introspect_schema(db_path) must inspect the provided database dynamically via sqlite_master and PRAGMA."
            )
            assert custom_schema["members"]["foreign_keys"] == [
                {"column": "team_id", "references_table": "teams", "references_column": "id"}
            ], "introspect_schema(db_path) must extract foreign keys via PRAGMA foreign_key_list."
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"Schema introspection failed: {exc}") from exc

    return "Step 1 complete! Dynamic SQLite schema introspection verified."

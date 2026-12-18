from pathlib import Path
import re
import sqlite3
from typing import Any


def resolve_data_dir() -> Path:
    for candidate in (
        Path("app/project_data/sql_memory_agent"),
        Path("tutorials/sql_memory_agent/data"),
        Path("data"),
        Path("../data"),
    ):
        if (candidate / "support.db").exists():
            return candidate
    if "__file__" in globals():
        here = Path(__file__).resolve()
        for candidate in (
            here.parent.parent / "data",
            here.parent.parent.parent / "project_data" / "sql_memory_agent",
        ):
            if (candidate / "support.db").exists():
                return candidate
    return Path("/app/app/project_data/sql_memory_agent")


DATA_DIR = resolve_data_dir()


def validate_readonly_sql(sql: str, max_limit: int = 50) -> str:
    """Validate that sql is a single read-only SELECT/WITH query and cap LIMIT."""
    # TODO: Implement or reuse the read-only SQL sandbox validator from Step 2.
    raise NotImplementedError("Implement validate_readonly_sql")


def run_safe_query(
    sql: str,
    db_path: Path | str | None = None,
    max_limit: int = 50,
) -> dict[str, Any]:
    """Execute a validated read-only SQL query in SQLite ?mode=ro URI mode.

    Returns:
        On success:
            {
                "ok": True,
                "sql": <validated_sql>,
                "columns": [str, ...],
                "rows": [dict, ...],
                "row_count": int,
                "error": None,
            }
        On validation or SQLite execution error:
            {
                "ok": False,
                "sql": <sql>,
                "columns": [],
                "rows": [],
                "row_count": 0,
                "error": "SQLError: <message>. Hint: <recovery_hint>",
            }
    """
    # TODO:
    # 1. Validate sql via validate_readonly_sql(sql, max_limit=max_limit).
    # 2. Open target DB (default DATA_DIR / "support.db") with ?mode=ro URI and a read-only set_authorizer.
    # 3. Return structured rows/columns on success, or an actionable SQLError hint on failure.
    raise NotImplementedError("Implement run_safe_query")


if __name__ == "__main__":
    print(run_safe_query("SELECT id, name, tier FROM customers ORDER BY id"))
    print(run_safe_query("SELECT * FROM missing_table"))

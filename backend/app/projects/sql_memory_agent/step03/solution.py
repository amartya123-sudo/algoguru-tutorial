from pathlib import Path
import re
import sqlite3
from typing import Any
from pydantic import BaseModel, Field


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

_FORBIDDEN_KEYWORDS = frozenset(
    {
        "INSERT",
        "UPDATE",
        "DELETE",
        "DROP",
        "ALTER",
        "CREATE",
        "REPLACE",
        "TRUNCATE",
        "ATTACH",
        "DETACH",
        "PRAGMA",
        "VACUUM",
        "REINDEX",
        "GRANT",
        "REVOKE",
        "BEGIN",
        "COMMIT",
        "ROLLBACK",
        "SAVEPOINT",
        "RELEASE",
        "EXPLAIN",
        "LOAD_EXTENSION",
    }
)


class QueryResult(BaseModel):
    ok: bool
    sql: str
    columns: list[str] = Field(default_factory=list)
    rows: list[dict[str, Any]] = Field(default_factory=list)
    row_count: int = 0
    error: str | None = None


def _mask_literals_and_strip_trailing_semicolon(sql: str) -> tuple[str, str, list[int]]:
    text = sql.strip()
    if not text:
        raise ValueError("SQL query must not be empty")

    n = len(text)
    masked: list[str] = []
    depths: list[int] = []
    semicolons: list[int] = []
    quote: str | None = None
    depth = 0
    i = 0

    while i < n:
        ch = text[i]
        if quote is not None:
            masked.append(" ")
            depths.append(depth)
            if ch == quote:
                if i + 1 < n and text[i + 1] == quote:
                    masked.append(" ")
                    depths.append(depth)
                    i += 2
                    continue
                quote = None
            i += 1
            continue

        if ch in ("'", '"'):
            quote = ch
            masked.append(" ")
            depths.append(depth)
            i += 1
            continue

        if ch == "-" and i + 1 < n and text[i + 1] == "-":
            raise ValueError("SQL comments are not allowed in read-only sandbox")
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            raise ValueError("SQL block comments are not allowed in read-only sandbox")

        if ch == "(":
            depth += 1
            masked.append(ch)
            depths.append(depth)
        elif ch == ")":
            depth -= 1
            if depth < 0:
                raise ValueError("Unbalanced parentheses in SQL query")
            masked.append(ch)
            depths.append(depth)
        else:
            if ch == ";":
                semicolons.append(i)
            masked.append(ch)
            depths.append(depth)
        i += 1

    if quote is not None:
        raise ValueError("Unterminated literal in SQL query")
    if depth != 0:
        raise ValueError("Unbalanced parentheses in SQL query")

    if semicolons:
        if len(semicolons) > 1 or semicolons[0] != n - 1:
            raise ValueError("Multiple SQL statements are not allowed")
        text = text[:-1].rstrip()
        masked = masked[: len(text)]
        depths = depths[: len(text)]

    if not text:
        raise ValueError("SQL query must not be empty")

    return text, "".join(masked), depths


def validate_readonly_sql(sql: str, max_limit: int = 50) -> str:
    """Validate that sql is a single read-only SELECT/WITH query and cap LIMIT."""
    if not isinstance(sql, str):
        raise ValueError("SQL query must be a string")
    if max_limit < 1:
        raise ValueError("max_limit must be at least 1")

    cleaned, masked, depths = _mask_literals_and_strip_trailing_semicolon(sql)

    if not re.match(r"^\s*(SELECT|WITH)\b", masked, re.IGNORECASE):
        raise ValueError("Only read-only SELECT or WITH statements are permitted")

    for token in re.findall(r"\b[A-Z_][A-Z0-9_]*\b", masked.upper()):
        if token in _FORBIDDEN_KEYWORDS:
            raise ValueError(f"Forbidden SQL keyword detected: {token}")

    limit_match = re.search(
        r"\bLIMIT\s+(-?\d+)(?:\s+OFFSET\s+\d+)?\s*$",
        masked,
        re.IGNORECASE,
    )
    if limit_match and depths[limit_match.start()] == 0:
        limit_val = int(limit_match.group(1))
        if limit_val <= 0:
            raise ValueError("LIMIT must be a positive integer")
        if limit_val > max_limit:
            start, end = limit_match.span(1)
            cleaned = f"{cleaned[:start]}{max_limit}{cleaned[end:]}"
        return cleaned

    if re.search(r"\bLIMIT\b", masked[max(0, len(masked) - 40) :], re.IGNORECASE):
        tail_match = re.search(r"\bLIMIT\b(.*)$", masked, re.IGNORECASE)
        if tail_match and depths[tail_match.start()] == 0:
            raise ValueError("LIMIT must specify a positive integer")

    return f"{cleaned} LIMIT {max_limit}"


def _readonly_authorizer(action: int, arg1: Any, arg2: Any, dbname: Any, source: Any) -> int:
    if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ):
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_FUNCTION and str(arg2 or "").lower() != "load_extension":
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def _format_sqlite_error(conn: sqlite3.Connection, exc: sqlite3.Error) -> str:
    msg = str(exc)
    tables = [
        r[0]
        for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
    ]
    tables_hint = ", ".join(tables) if tables else "none"
    if "no such table" in msg.lower():
        return f"SQLError: {msg}. Hint: Available tables are [{tables_hint}]."
    if "no such column" in msg.lower():
        return f"SQLError: {msg}. Hint: Inspect table columns before querying (tables: {tables_hint})."
    return f"SQLError: {msg}. Hint: Verify SQLite SELECT syntax and column names (tables: {tables_hint})."


def run_safe_query(
    sql: str,
    db_path: Path | str | None = None,
    max_limit: int = 50,
) -> dict[str, Any]:
    """Execute a validated read-only SQL query in SQLite ?mode=ro URI mode."""
    try:
        safe_sql = validate_readonly_sql(sql, max_limit=max_limit)
    except ValueError as exc:
        return QueryResult(
            ok=False,
            sql=str(sql),
            error=f"SQLError: {exc}. Hint: Use a single read-only SELECT or WITH query.",
        ).model_dump()

    target = Path(db_path) if db_path is not None else (DATA_DIR / "support.db")
    if not target.exists():
        return QueryResult(
            ok=False,
            sql=safe_sql,
            error=f"SQLError: Database file not found at {target}. Hint: Check resolve_data_dir().",
        ).model_dump()

    conn = sqlite3.connect(f"file:{target.resolve()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        conn.set_authorizer(_readonly_authorizer)
        cursor = conn.execute(safe_sql)
        columns = [desc[0] for desc in (cursor.description or [])]
        rows = [dict(row) for row in cursor.fetchall()]
        return QueryResult(
            ok=True,
            sql=safe_sql,
            columns=columns,
            rows=rows,
            row_count=len(rows),
            error=None,
        ).model_dump()
    except sqlite3.Error as exc:
        return QueryResult(
            ok=False,
            sql=safe_sql,
            error=_format_sqlite_error(conn, exc),
        ).model_dump()
    finally:
        conn.close()


if __name__ == "__main__":
    ok_res = run_safe_query("SELECT id, name, tier FROM customers ORDER BY id", max_limit=3)
    assert ok_res["ok"] is True
    assert ok_res["row_count"] == 3
    assert ok_res["rows"][0]["name"] == "Alice Chen"

    bad_table = run_safe_query("SELECT * FROM users")
    assert bad_table["ok"] is False
    assert "SQLError:" in bad_table["error"]
    assert "customers" in bad_table["error"]

    blocked = run_safe_query("DELETE FROM orders")
    assert blocked["ok"] is False
    assert "SQLError:" in blocked["error"]
    print("Safe query OK:", ok_res["row_count"], "rows | Bad query error:", bad_table["error"])

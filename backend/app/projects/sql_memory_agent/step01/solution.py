from pathlib import Path
import re
import sqlite3
from typing import Any
from pydantic import BaseModel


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
_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class ColumnInfo(BaseModel):
    name: str
    type: str
    notnull: bool
    default: Any = None
    primary_key: bool


class ForeignKeyInfo(BaseModel):
    column: str
    references_table: str
    references_column: str


class TableSchema(BaseModel):
    columns: list[ColumnInfo]
    foreign_keys: list[ForeignKeyInfo]


def introspect_schema(db_path: Path | str | None = None) -> dict[str, dict[str, Any]]:
    """Introspect all user tables, columns, and foreign keys in a SQLite database."""
    target = Path(db_path) if db_path is not None else (DATA_DIR / "support.db")
    if not target.exists():
        raise FileNotFoundError(f"SQLite database not found: {target}")

    conn = sqlite3.connect(f"file:{target.resolve()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        tables = [
            row["name"]
            for row in conn.execute(
                """
                SELECT name
                FROM sqlite_master
                WHERE type = 'table' AND name NOT LIKE 'sqlite_%'
                ORDER BY name ASC
                """
            ).fetchall()
        ]

        schema: dict[str, dict[str, Any]] = {}
        for table in tables:
            if not _IDENT_RE.fullmatch(table):
                raise ValueError(f"Unsafe SQLite table identifier: {table}")

            col_rows = conn.execute(f'PRAGMA table_info("{table}")').fetchall()
            columns = [
                ColumnInfo(
                    name=row["name"],
                    type=row["type"] or "ANY",
                    notnull=bool(row["notnull"]),
                    default=row["dflt_value"],
                    primary_key=bool(row["pk"]),
                )
                for row in col_rows
            ]

            fk_rows = conn.execute(f'PRAGMA foreign_key_list("{table}")').fetchall()
            foreign_keys = [
                ForeignKeyInfo(
                    column=row["from"],
                    references_table=row["table"],
                    references_column=row["to"],
                )
                for row in fk_rows
            ]

            schema[table] = TableSchema(
                columns=columns,
                foreign_keys=foreign_keys,
            ).model_dump()
        return schema
    finally:
        conn.close()


if __name__ == "__main__":
    schema = introspect_schema()
    assert set(schema.keys()) == {
        "audit_logs",
        "customers",
        "episodic_memory",
        "orders",
        "tickets",
    }
    assert any(
        col["name"] == "id" and col["primary_key"] is True
        for col in schema["customers"]["columns"]
    )
    assert schema["orders"]["foreign_keys"] == [
        {
            "column": "customer_id",
            "references_table": "customers",
            "references_column": "id",
        }
    ]
    print("Introspected tables:", sorted(schema.keys()))

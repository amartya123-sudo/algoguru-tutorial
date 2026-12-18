from pathlib import Path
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


def introspect_schema(db_path: Path | str | None = None) -> dict[str, dict[str, Any]]:
    """Introspect all user tables, columns, and foreign keys in a SQLite database.

    Returns:
        {
            table_name: {
                "columns": [
                    {
                        "name": str,
                        "type": str,
                        "notnull": bool,
                        "default": Any,
                        "primary_key": bool,
                    },
                    ...
                ],
                "foreign_keys": [
                    {
                        "column": str,
                        "references_table": str,
                        "references_column": str,
                    },
                    ...
                ],
            },
            ...
        }
    """
    # TODO: Open db_path (default DATA_DIR / "support.db") in read-only URI mode (?mode=ro),
    # query sqlite_master for user tables (excluding sqlite_% internal tables),
    # and run PRAGMA table_info(...) and PRAGMA foreign_key_list(...) per table.
    raise NotImplementedError("Implement introspect_schema")


if __name__ == "__main__":
    schema = introspect_schema()
    print("Tables:", sorted(schema.keys()))
    for table_name, meta in schema.items():
        print(table_name, "->", len(meta["columns"]), "cols,", len(meta["foreign_keys"]), "FKs")

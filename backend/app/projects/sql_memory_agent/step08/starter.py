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


def open_isolated_db(db_path: Path | str | None = None) -> sqlite3.Connection:
    """Copy support.db (read-only) into an isolated :memory: SQLite connection."""
    source = Path(db_path) if db_path is not None else (DATA_DIR / "support.db")
    src_conn = sqlite3.connect(f"file:{source.resolve()}?mode=ro", uri=True)
    mem_conn = sqlite3.connect(":memory:")
    src_conn.backup(mem_conn)
    src_conn.close()
    mem_conn.row_factory = sqlite3.Row
    mem_conn.execute("PRAGMA foreign_keys = ON;")
    return mem_conn


def compute_payload_hash(
    action_type: str,
    target_id: int | str,
    params: dict[str, Any],
) -> str:
    """Compute a deterministic SHA-256 hex digest over the canonical action payload."""
    # TODO: Implement canonical JSON + SHA-256 hex digest matching Step 7.
    raise NotImplementedError("Implement compute_payload_hash")


def propose_sensitive_action(
    action_type: str,
    target_id: int | str,
    params: dict[str, Any],
    reason: str = "",
    nonce: str | int = 1,
) -> dict[str, Any]:
    """Create a PENDING_APPROVAL proposal dict with payload_hash and approval_token."""
    # TODO: Reuse your Step 7 implementation.
    raise NotImplementedError("Implement propose_sensitive_action")


def execute_approved_action(
    conn: sqlite3.Connection,
    proposal: dict[str, Any],
    approval_token: str,
    consumed_tokens: set[str] | None = None,
    executed_at: str | None = None,
) -> dict[str, Any]:
    """Verify single-use approval token, non-replay, and payload hash, then update DB + audit_logs.

    Returns:
        On success:
            {
                "ok": True,
                "status": "EXECUTED",
                "action_type": str,
                "target_id": str,
                "audit_log_id": int,
                "details": dict[str, Any],
            }
        On rejection (with zero DB mutation):
            {
                "ok": False,
                "status": "REJECTED",
                "error": str,
            }
    """
    # TODO:
    # 1. Verify proposal status == "PENDING_APPROVAL", not consumed, and approval_token not in consumed_tokens.
    # 2. Verify approval_token using hmac.compare_digest and verify payload integrity by recomputing payload_hash.
    # 3. Check audit_logs on conn so previously used token digests cannot be replayed.
    # 4. Inside an atomic transaction (BEGIN ... COMMIT / ROLLBACK), apply the mutation
    #    (refund_order / tier_upgrade / credit_adjustment) and insert an audit_logs record.
    # 5. Mark proposal consumed and add approval_token to consumed_tokens.
    raise NotImplementedError("Implement execute_approved_action")


if __name__ == "__main__":
    conn = open_isolated_db()
    prop = propose_sensitive_action("refund_order", 102, {"amount_cents": 4900}, reason="Duplicate charge")
    res = execute_approved_action(conn, prop, prop["approval_token"], consumed_tokens=set())
    print("Execution result:", res)

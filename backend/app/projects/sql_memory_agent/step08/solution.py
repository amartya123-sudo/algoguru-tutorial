from datetime import datetime, timezone
import hashlib
import hmac
import json
from pathlib import Path
import sqlite3
from typing import Any, Literal
from pydantic import BaseModel, Field, field_validator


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
    if not source.exists():
        raise FileNotFoundError(f"SQLite database not found: {source}")
    src_conn = sqlite3.connect(f"file:{source.resolve()}?mode=ro", uri=True)
    mem_conn = sqlite3.connect(":memory:")
    src_conn.backup(mem_conn)
    src_conn.close()
    mem_conn.row_factory = sqlite3.Row
    mem_conn.execute("PRAGMA foreign_keys = ON;")
    return mem_conn


class RefundParams(BaseModel):
    amount_cents: int = Field(gt=0)


class TierUpgradeParams(BaseModel):
    new_tier: Literal["free", "pro", "enterprise"]


class CreditAdjustmentParams(BaseModel):
    delta_cents: int

    @field_validator("delta_cents")
    @classmethod
    def _nonzero_delta(cls, value: int) -> int:
        if value == 0:
            raise ValueError("delta_cents must be non-zero")
        return value


_PARAM_VALIDATORS = {
    "refund_order": RefundParams,
    "tier_upgrade": TierUpgradeParams,
    "credit_adjustment": CreditAdjustmentParams,
}


def compute_payload_hash(
    action_type: str,
    target_id: int | str,
    params: dict[str, Any],
) -> str:
    """Compute a deterministic SHA-256 hex digest over the canonical action payload."""
    canonical = json.dumps(
        {
            "action_type": str(action_type),
            "target_id": str(target_id),
            "params": params,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def propose_sensitive_action(
    action_type: str,
    target_id: int | str,
    params: dict[str, Any],
    reason: str = "",
    nonce: str | int = 1,
) -> dict[str, Any]:
    """Create a PENDING_APPROVAL proposal dict with payload_hash and approval_token."""
    if action_type not in _PARAM_VALIDATORS:
        raise ValueError(f"Unsupported sensitive action_type: {action_type}")
    clean_target = str(target_id).strip()
    if not clean_target:
        raise ValueError("target_id must not be empty")
    clean_params = _PARAM_VALIDATORS[action_type](**params).model_dump()
    payload_hash = compute_payload_hash(action_type, clean_target, clean_params)
    token_digest = hashlib.sha256(f"{payload_hash}:{nonce}".encode("utf-8")).hexdigest()[:24]
    return {
        "status": "PENDING_APPROVAL",
        "requires_human_approval": True,
        "action_type": action_type,
        "target_id": clean_target,
        "params": clean_params,
        "reason": reason.strip(),
        "payload_hash": payload_hash,
        "approval_token": f"apr_{token_digest}",
        "consumed": False,
    }


def _reject(error: str) -> dict[str, Any]:
    return {"ok": False, "status": "REJECTED", "error": error}


def execute_approved_action(
    conn: sqlite3.Connection,
    proposal: dict[str, Any],
    approval_token: str,
    consumed_tokens: set[str] | None = None,
    executed_at: str | None = None,
) -> dict[str, Any]:
    """Verify single-use approval token, non-replay, and payload hash, then update DB + audit_logs."""
    if not isinstance(proposal, dict):
        return _reject("Invalid proposal object")
    if proposal.get("consumed") is True or proposal.get("status") != "PENDING_APPROVAL":
        return _reject("Proposal is already consumed or not in PENDING_APPROVAL status")

    token_str = str(approval_token or "")
    expected_token = str(proposal.get("approval_token", ""))
    if not token_str or not hmac.compare_digest(token_str, expected_token):
        return _reject("Invalid approval token")

    if consumed_tokens is not None and token_str in consumed_tokens:
        return _reject("Approval token has already been used (replay blocked)")

    action_type = str(proposal.get("action_type", ""))
    target_id = str(proposal.get("target_id", ""))
    params = proposal.get("params")
    if action_type not in _PARAM_VALIDATORS or not isinstance(params, dict):
        return _reject("Invalid action_type or params in proposal")

    try:
        clean_params = _PARAM_VALIDATORS[action_type](**params).model_dump()
    except Exception as exc:
        return _reject(f"Invalid proposal parameters: {exc}")

    recomputed_hash = compute_payload_hash(action_type, target_id, clean_params)
    stored_hash = str(proposal.get("payload_hash", ""))
    if not hmac.compare_digest(recomputed_hash, stored_hash):
        return _reject("Payload integrity check failed: payload_hash mismatch")

    token_digest = hashlib.sha256(token_str.encode("utf-8")).hexdigest()[:16]
    existing_logs = conn.execute(
        "SELECT details FROM audit_logs WHERE action_type = ? AND target_id = ?",
        (action_type, target_id),
    ).fetchall()
    for row in existing_logs:
        try:
            detail_obj = json.loads(row[0])
            if detail_obj.get("token_digest") == token_digest:
                return _reject("Approval token digest already exists in audit_logs (replay blocked)")
        except Exception:
            continue

    ts = executed_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    details_dict = {
        "params": clean_params,
        "payload_hash": recomputed_hash,
        "token_digest": token_digest,
        "reason": str(proposal.get("reason", "")),
    }

    if conn.in_transaction:
        conn.commit()

    conn.row_factory = sqlite3.Row
    try:
        conn.execute("BEGIN")
        if action_type == "refund_order":
            order_id = int(target_id)
            amount_cents = int(clean_params["amount_cents"])
            order = conn.execute(
                "SELECT id, amount_cents, status FROM orders WHERE id = ?",
                (order_id,),
            ).fetchone()
            if order is None:
                conn.rollback()
                return _reject(f"Order {order_id} not found")
            if order["status"] == "refunded":
                conn.rollback()
                return _reject(f"Order {order_id} is already refunded")
            if amount_cents > int(order["amount_cents"]):
                conn.rollback()
                return _reject(f"Refund amount {amount_cents} exceeds order total {order['amount_cents']}")
            conn.execute(
                "UPDATE orders SET status = 'refunded' WHERE id = ?",
                (order_id,),
            )

        elif action_type == "tier_upgrade":
            customer_id = int(target_id)
            new_tier = clean_params["new_tier"]
            customer = conn.execute(
                "SELECT id, tier FROM customers WHERE id = ?",
                (customer_id,),
            ).fetchone()
            if customer is None:
                conn.rollback()
                return _reject(f"Customer {customer_id} not found")
            conn.execute(
                "UPDATE customers SET tier = ? WHERE id = ?",
                (new_tier, customer_id),
            )

        elif action_type == "credit_adjustment":
            customer_id = int(target_id)
            delta_cents = int(clean_params["delta_cents"])
            customer = conn.execute(
                "SELECT id, credit_balance FROM customers WHERE id = ?",
                (customer_id,),
            ).fetchone()
            if customer is None:
                conn.rollback()
                return _reject(f"Customer {customer_id} not found")
            new_balance = int(customer["credit_balance"]) + delta_cents
            if new_balance < 0:
                conn.rollback()
                return _reject("Credit balance cannot become negative")
            conn.execute(
                "UPDATE customers SET credit_balance = ? WHERE id = ?",
                (new_balance, customer_id),
            )

        cur = conn.execute(
            """
            INSERT INTO audit_logs (action_type, target_id, details, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (action_type, target_id, json.dumps(details_dict, sort_keys=True), ts),
        )
        audit_log_id = int(cur.lastrowid)
        conn.commit()
    except Exception as exc:
        conn.rollback()
        return _reject(f"Transactional execution failed: {exc}")

    proposal["consumed"] = True
    proposal["status"] = "EXECUTED"
    if consumed_tokens is not None:
        consumed_tokens.add(token_str)

    return {
        "ok": True,
        "status": "EXECUTED",
        "action_type": action_type,
        "target_id": target_id,
        "audit_log_id": audit_log_id,
        "details": details_dict,
    }


if __name__ == "__main__":
    conn = open_isolated_db()
    consumed: set[str] = set()
    prop = propose_sensitive_action("refund_order", 102, {"amount_cents": 4900}, reason="Duplicate charge")

    bad = execute_approved_action(conn, prop, "apr_wrong", consumed_tokens=consumed)
    assert bad["ok"] is False

    ok = execute_approved_action(conn, prop, prop["approval_token"], consumed_tokens=consumed)
    assert ok["ok"] is True and ok["status"] == "EXECUTED"

    replay = execute_approved_action(conn, prop, prop["approval_token"], consumed_tokens=consumed)
    assert replay["ok"] is False and replay["status"] == "REJECTED"

    order_row = conn.execute("SELECT status FROM orders WHERE id = 102").fetchone()
    assert order_row["status"] == "refunded"
    print("Approved execution result:", ok)

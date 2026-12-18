from typing import Any


def compute_payload_hash(
    action_type: str,
    target_id: int | str,
    params: dict[str, Any],
) -> str:
    """Compute a deterministic SHA-256 hex digest over the canonical action payload."""
    # TODO: Serialize {"action_type": action_type, "target_id": str(target_id), "params": params}
    # with sort_keys=True and compact separators (",", ":"), then return SHA-256 hex digest.
    raise NotImplementedError("Implement compute_payload_hash")


def propose_sensitive_action(
    action_type: str,
    target_id: int | str,
    params: dict[str, Any],
    reason: str = "",
    nonce: str | int = 1,
) -> dict[str, Any]:
    """Halt a state-mutating action behind a PENDING_APPROVAL proposal with token & payload hash.

    Supported action_type values and params:
    - "refund_order": {"amount_cents": int > 0}
    - "tier_upgrade": {"new_tier": "free" | "pro" | "enterprise"}
    - "credit_adjustment": {"delta_cents": non-zero int}

    Returns:
        {
            "status": "PENDING_APPROVAL",
            "requires_human_approval": True,
            "action_type": str,
            "target_id": str,
            "params": dict[str, Any],
            "reason": str,
            "payload_hash": str,       # 64-char SHA-256 hex digest
            "approval_token": str,     # deterministic "apr_<24-hex>" single-use token
            "consumed": False,
        }
    """
    # TODO: Validate action_type + params via Pydantic, compute payload_hash and approval_token,
    # and return the PENDING_APPROVAL proposal dictionary without executing any DB write.
    raise NotImplementedError("Implement propose_sensitive_action")


if __name__ == "__main__":
    p1 = propose_sensitive_action("refund_order", 102, {"amount_cents": 4900}, reason="Duplicate charge")
    p2 = propose_sensitive_action("tier_upgrade", 2, {"new_tier": "pro"}, reason="Customer request")
    print("Refund proposal:", p1)
    print("Tier proposal:", p2)

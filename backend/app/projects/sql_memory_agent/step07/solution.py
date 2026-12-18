import hashlib
import json
from typing import Any, Literal
from pydantic import BaseModel, Field, field_validator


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


class ActionProposal(BaseModel):
    status: Literal["PENDING_APPROVAL", "EXECUTED", "REJECTED"] = "PENDING_APPROVAL"
    requires_human_approval: bool = True
    action_type: Literal["refund_order", "tier_upgrade", "credit_adjustment"]
    target_id: str
    params: dict[str, Any]
    reason: str = ""
    payload_hash: str
    approval_token: str
    consumed: bool = False


_PARAM_VALIDATORS = {
    "refund_order": RefundParams,
    "tier_upgrade": TierUpgradeParams,
    "credit_adjustment": CreditAdjustmentParams,
}


def _validate_action_params(action_type: str, params: dict[str, Any]) -> dict[str, Any]:
    if action_type not in _PARAM_VALIDATORS:
        raise ValueError(f"Unsupported sensitive action_type: {action_type}")
    if not isinstance(params, dict):
        raise ValueError("params must be a dictionary")
    model = _PARAM_VALIDATORS[action_type](**params)
    return model.model_dump()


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
    """Halt a state-mutating action behind a PENDING_APPROVAL proposal with token & payload hash."""
    clean_target = str(target_id).strip()
    if not clean_target:
        raise ValueError("target_id must not be empty")

    clean_params = _validate_action_params(action_type, params)
    payload_hash = compute_payload_hash(action_type, clean_target, clean_params)
    token_digest = hashlib.sha256(f"{payload_hash}:{nonce}".encode("utf-8")).hexdigest()[:24]
    approval_token = f"apr_{token_digest}"

    return ActionProposal(
        status="PENDING_APPROVAL",
        requires_human_approval=True,
        action_type=action_type,
        target_id=clean_target,
        params=clean_params,
        reason=reason.strip(),
        payload_hash=payload_hash,
        approval_token=approval_token,
        consumed=False,
    ).model_dump()


if __name__ == "__main__":
    p1 = propose_sensitive_action("refund_order", 102, {"amount_cents": 4900}, reason="Duplicate charge")
    p1_repeat = propose_sensitive_action("refund_order", 102, {"amount_cents": 4900}, reason="Duplicate charge")
    assert p1["status"] == "PENDING_APPROVAL"
    assert p1["requires_human_approval"] is True
    assert p1["consumed"] is False
    assert p1["payload_hash"] == p1_repeat["payload_hash"]
    assert p1["approval_token"] == p1_repeat["approval_token"]

    p2 = propose_sensitive_action("tier_upgrade", 2, {"new_tier": "pro"}, reason="Customer request")
    assert p2["approval_token"] != p1["approval_token"]
    print("Refund proposal:", p1)
    print("Tier proposal:", p2)

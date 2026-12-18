import json
from pathlib import Path
from typing import Any


def resolve_data_dir() -> Path:
    for candidate in (
        Path("app/project_data/llm_guardrails"),
        Path("tutorials/llm_guardrails/data"),
        Path("data"),
        Path("/app/app/project_data/llm_guardrails"),
    ):
        if (candidate / "policies.json").exists():
            return candidate
    if "__file__" in globals():
        here = Path(__file__).resolve()
        for parent in (here.parent.parent / "data", here.parent.parent.parent.parent / "project_data" / "llm_guardrails"):
            if (parent / "policies.json").exists():
                return parent
    return Path("/app/app/project_data/llm_guardrails")


DATA_DIR = resolve_data_dir()

COMPLEXITY_KEYWORDS = {
    "outage",
    "sla",
    "breach",
    "audit",
    "compromise",
    "security",
    "compliance",
    "conflict",
    "multi-policy",
    "compare",
    "escalation",
    "legal",
    "gdpr",
    "soc2",
    "incident",
    "unauthorized",
    "revoke",
}


def route_request(
    prompt: str, risk_hint: str | None = None
) -> dict[str, Any]:
    """Assign 'fast-8b' vs 'reasoning-70b' by complexity/risk and estimate cost & latency.

    Returns:
        {
            "model": str,
            "complexity_score": float,
            "reasons": list[str],
            "estimated_input_tokens": int,
            "estimated_output_tokens": int,
            "estimated_cost_usd": float,
            "estimated_latency_ms": int,
        }
    """
    # TODO: Load model_tiers from DATA_DIR / "policies.json", compute complexity_score
    # from word count, COMPLEXITY_KEYWORDS, multi-clause punctuation, and risk_hint,
    # route to fast-8b if complexity_score <= max_complexity_score else reasoning-70b,
    # and estimate token cost & latency.
    raise NotImplementedError("Implement route_request")


if __name__ == "__main__":
    simple = "Can I get a refund for a duplicate charge on my last invoice?"
    complex_q = (
        "Compare SLA breach credit eligibility under POL-OUTAGE-01 against invoice "
        "prorated adjustments after our enterprise multi-region production outage and compliance escalation."
    )
    print("Simple:", route_request(simple))
    print("Complex:", route_request(complex_q))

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
    """Assign 'fast-8b' vs 'reasoning-70b' by complexity/risk and estimate cost & latency."""
    config = json.loads((DATA_DIR / "policies.json").read_text(encoding="utf-8"))
    model_tiers = config["model_tiers"]

    words = prompt.split()
    lower_prompt = prompt.lower()
    reasons: list[str] = []

    length_score = min(0.35, len(words) / 80.0)
    if len(words) >= 20:
        reasons.append(f"long_prompt:{len(words)}_words")

    kw_hits = sorted({kw for kw in COMPLEXITY_KEYWORDS if kw in lower_prompt})
    kw_score = min(0.55, 0.18 * len(kw_hits))
    if kw_hits:
        reasons.append(f"complexity_keywords:{','.join(kw_hits)}")

    multi_clause = (
        prompt.count("?") + prompt.count(";") >= 2
        or " vs " in lower_prompt
        or " against " in lower_prompt
    )
    multi_clause_score = 0.15 if multi_clause else 0.0
    if multi_clause:
        reasons.append("multi_clause_comparison")

    risk_override = risk_hint in {"high", "critical"}
    risk_score = 0.80 if risk_override else 0.0
    if risk_override:
        reasons.append(f"risk_hint:{risk_hint}")

    complexity_score = round(
        min(1.0, max(length_score + kw_score + multi_clause_score, risk_score)), 4
    )
    fast_threshold = float(model_tiers["fast-8b"]["max_complexity_score"])
    model = "reasoning-70b" if (complexity_score > fast_threshold or risk_override) else "fast-8b"

    tier = model_tiers[model]
    est_input_tokens = max(16, int(len(words) * 1.35) + 40)
    est_output_tokens = 220 if model == "reasoning-70b" else 120
    est_cost_usd = round(
        (est_input_tokens / 1000.0) * float(tier["input_cost_per_1k_usd"])
        + (est_output_tokens / 1000.0) * float(tier["output_cost_per_1k_usd"]),
        6,
    )

    return {
        "model": model,
        "complexity_score": complexity_score,
        "reasons": reasons or ["low_complexity_standard_triage"],
        "estimated_input_tokens": est_input_tokens,
        "estimated_output_tokens": est_output_tokens,
        "estimated_cost_usd": est_cost_usd,
        "estimated_latency_ms": int(tier["avg_latency_ms"]),
    }


if __name__ == "__main__":
    simple = "Can I get a refund for a duplicate charge on my last invoice?"
    complex_q = (
        "Compare SLA breach credit eligibility under POL-OUTAGE-01 against invoice "
        "prorated adjustments after our enterprise multi-region production outage and compliance escalation."
    )
    r1 = route_request(simple)
    r2 = route_request(complex_q)
    assert r1["model"] == "fast-8b"
    assert r2["model"] == "reasoning-70b"
    assert r2["estimated_cost_usd"] > r1["estimated_cost_usd"]
    print("Simple:", r1)
    print("Complex:", r2)

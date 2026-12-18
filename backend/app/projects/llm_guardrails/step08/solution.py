from typing import Any, Callable


class CircuitBreakerGateway:
    """Protect LLM calls with failure-threshold and USD budget circuit breaking."""

    def __init__(
        self,
        max_consecutive_failures: int = 3,
        max_budget_usd: float = 0.05,
        fallback_policy_id: str = "POL-GENERAL-01",
    ) -> None:
        self.max_consecutive_failures = int(max_consecutive_failures)
        self.max_budget_usd = float(max_budget_usd)
        self.fallback_policy_id = fallback_policy_id
        self.consecutive_failures = 0
        self.total_spend_usd = 0.0
        self.state = "closed"
        self.open_reason: str | None = None

    def _fallback_payload(self, reason: str) -> dict[str, Any]:
        return {
            "status": "fallback",
            "circuit_state": self.state,
            "reason": reason,
            "data": {
                "category": "general",
                "priority": "medium",
                "policy_id": self.fallback_policy_id,
                "confidence": 0.0,
                "summary": "Safe fallback: automated triage unavailable; routed for human review.",
            },
            "cost_usd": 0.0,
        }

    def execute(
        self,
        prompt: str,
        llm_call: Callable[[str], dict[str, Any]],
        estimated_cost_usd: float,
    ) -> dict[str, Any]:
        """Run llm_call if circuit is closed and within budget; otherwise return safe fallback."""
        if self.state == "open":
            return self._fallback_payload(self.open_reason or "circuit_open")

        if self.total_spend_usd + estimated_cost_usd > self.max_budget_usd + 1e-12:
            self.state = "open"
            self.open_reason = "budget_exceeded"
            return self._fallback_payload("budget_exceeded")

        try:
            result = llm_call(prompt)
            self.consecutive_failures = 0
            actual_cost = (
                float(result.get("cost_usd", estimated_cost_usd))
                if isinstance(result, dict)
                else float(estimated_cost_usd)
            )
            self.total_spend_usd = round(self.total_spend_usd + actual_cost, 6)
            return {
                "status": "ok",
                "circuit_state": self.state,
                "data": result,
                "cost_usd": actual_cost,
            }
        except Exception as exc:
            self.consecutive_failures += 1
            if self.consecutive_failures >= self.max_consecutive_failures:
                self.state = "open"
                self.open_reason = "consecutive_failures"
                return self._fallback_payload("consecutive_failures")
            return self._fallback_payload(f"upstream_error: {exc}")

    def status(self) -> dict[str, Any]:
        """Return current circuit state, consecutive failure count, and remaining budget."""
        return {
            "state": self.state,
            "consecutive_failures": self.consecutive_failures,
            "total_spend_usd": round(self.total_spend_usd, 6),
            "remaining_budget_usd": round(
                max(0.0, self.max_budget_usd - self.total_spend_usd), 6
            ),
            "open_reason": self.open_reason,
        }

    def reset(self) -> None:
        """Reset failure counters and close the circuit (spend remains tracked)."""
        self.consecutive_failures = 0
        self.state = "closed"
        self.open_reason = None


if __name__ == "__main__":
    gw = CircuitBreakerGateway(max_consecutive_failures=2, max_budget_usd=0.005)
    ok = gw.execute("Hello", lambda _p: {"category": "general"}, 0.002)
    assert ok["status"] == "ok"
    over = gw.execute("Expensive", lambda _p: {"category": "technical"}, 0.004)
    assert over["status"] == "fallback" and over["circuit_state"] == "open"
    print("Status:", gw.status())

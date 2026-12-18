import json
from typing import Any, Callable


def reflect_on_answer(
    query: str,
    observations: list[dict[str, Any]],
    draft_answer: str,
    critic_llm: Any,
) -> dict[str, Any]:
    """Ask a read-only Critic LLM to verify grounding against tool observations."""
    # TODO: Call critic_llm.chat(...) and parse {'approved': bool, 'feedback': str}
    raise NotImplementedError("Implement reflect_on_answer")


def verify_with_reflection(
    query: str,
    observations: list[dict[str, Any]],
    initial_draft: str,
    critic_llm: Any,
    revise_fn: Callable[[str], str],
    max_reflections: int = 2,
) -> dict[str, Any]:
    """Verify draft answer and trigger targeted revision if Critic rejects it."""
    # TODO: Loop up to max_reflections; call reflect_on_answer and revise_fn(feedback)
    raise NotImplementedError("Implement verify_with_reflection")


if __name__ == "__main__":
    verdicts = iter(
        [
            '{"approved": false, "feedback": "Cite the exact SLA threshold 0.10% from observations."}',
            '{"approved": true, "feedback": "Grounded in tool observations."}',
        ]
    )

    class StubCritic:
        def chat(self, messages: list[dict[str, str]]) -> str:
            return next(verdicts)

    obs = [{"tool": "search_docs", "result": {"sla_max_error_pct": 0.10}}, {"tool": "calculate", "result": {"result": 0.30}}]
    result = verify_with_reflection(
        "Did us-east breach SLA?",
        obs,
        "Yes, error rate is 0.30%.",
        StubCritic(),
        lambda fb: "Yes, error rate is 0.30%, exceeding the 0.10% SLA threshold.",
    )
    print("Reflection result:", result)

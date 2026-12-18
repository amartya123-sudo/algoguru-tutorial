import json
from typing import Any, Callable


def reflect_on_answer(
    query: str,
    observations: list[dict[str, Any]],
    draft_answer: str,
    critic_llm: Any,
) -> dict[str, Any]:
    """Ask a read-only Critic LLM to verify grounding against tool observations."""
    raw = critic_llm.chat(
        [
            {
                "role": "system",
                "content": 'Verify that the draft answer is fully grounded in the observations. Reply ONLY with JSON: {"approved": true|false, "feedback": "..."}',
            },
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "query": query,
                        "observations": observations,
                        "draft_answer": draft_answer,
                    }
                ),
            },
        ]
    )
    parsed = json.loads(raw.strip())
    return {
        "approved": bool(parsed.get("approved", False)),
        "feedback": str(parsed.get("feedback", "")),
    }


def verify_with_reflection(
    query: str,
    observations: list[dict[str, Any]],
    initial_draft: str,
    critic_llm: Any,
    revise_fn: Callable[[str], str],
    max_reflections: int = 2,
) -> dict[str, Any]:
    """Verify draft answer and trigger targeted revision if Critic rejects it."""
    draft = initial_draft
    attempts = 0
    last_feedback = ""

    while attempts <= max_reflections:
        verdict = reflect_on_answer(query, observations, draft, critic_llm)
        last_feedback = verdict["feedback"]
        if verdict["approved"]:
            return {
                "approved": True,
                "final_answer": draft,
                "reflection_attempts": attempts,
                "feedback": last_feedback,
            }
        if attempts == max_reflections:
            break
        attempts += 1
        draft = revise_fn(last_feedback)

    return {
        "approved": False,
        "final_answer": draft,
        "reflection_attempts": attempts,
        "feedback": last_feedback,
    }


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

    obs = [
        {"tool": "search_docs", "result": {"sla_max_error_pct": 0.10}},
        {"tool": "calculate", "result": {"result": 0.30}},
    ]
    result = verify_with_reflection(
        "Did us-east breach SLA?",
        obs,
        "Yes, error rate is 0.30%.",
        StubCritic(),
        lambda fb: "Yes, error rate is 0.30%, exceeding the 0.10% SLA threshold.",
    )
    assert result["approved"] is True
    assert result["reflection_attempts"] == 1
    assert "0.10%" in result["final_answer"]
    print("Reflection result:", result)

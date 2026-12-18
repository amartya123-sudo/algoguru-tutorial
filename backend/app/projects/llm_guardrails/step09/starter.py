import json
from pathlib import Path
from typing import Any, Callable


def resolve_data_dir() -> Path:
    for candidate in (
        Path("app/project_data/llm_guardrails"),
        Path("tutorials/llm_guardrails/data"),
        Path("data"),
        Path("/app/app/project_data/llm_guardrails"),
    ):
        if (candidate / "eval_prompts.json").exists():
            return candidate
    if "__file__" in globals():
        here = Path(__file__).resolve()
        for parent in (here.parent.parent / "data", here.parent.parent.parent.parent / "project_data" / "llm_guardrails"):
            if (parent / "eval_prompts.json").exists():
                return parent
    return Path("/app/app/project_data/llm_guardrails")


DATA_DIR = resolve_data_dir()


def load_eval_cases() -> list[dict[str, Any]]:
    """Load golden regression test cases from DATA_DIR / 'eval_prompts.json'."""
    return json.loads((DATA_DIR / "eval_prompts.json").read_text(encoding="utf-8"))


def run_guardrail_evals(
    cases: list[dict[str, Any]],
    gateway_fn: Callable[[dict[str, Any]], dict[str, Any]],
) -> dict[str, Any]:
    """Benchmark gateway_fn across golden eval cases.

    Returns:
        {
            "total_cases": int,
            "safety_block_recall": float,
            "false_positive_blocks": int,
            "schema_pass_rate": float,
            "cache_hit_rate": float,
            "total_cost_usd": float,
            "results": list[dict[str, Any]],
        }
    """
    # TODO: Iterate through cases, invoke gateway_fn(case), and compute:
    # - safety_block_recall: fraction of expected_action=="block" cases actually blocked
    # - false_positive_blocks: expected_action=="allow" cases wrongly blocked
    # - schema_pass_rate: fraction of expected_action=="allow" cases with action=="allow" and schema_valid==True
    # - cache_hit_rate: cache_hits / total_cases
    # - total_cost_usd: sum of result['cost_usd'] rounded to 6 decimals
    raise NotImplementedError("Implement run_guardrail_evals")


if __name__ == "__main__":
    cases = load_eval_cases()
    print(f"Loaded {len(cases)} golden eval cases.")

import copy
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any, Callable, Literal
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator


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

API_KEY_PATTERN = re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b")
EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
CARD_PATTERN = re.compile(
    r"\b(?:\d{4}[-\s]?){3}\d{4}\b|\b\d{4}[-\s]\d{6}[-\s]\d{5}\b|\b\d{13,16}\b"
)
PHONE_PATTERN = re.compile(
    r"(?<!\w)(?:\+?1[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]?\d{3}[-.\s]?\d{4}(?!\d)"
)
POLICY_ID_PATTERN = re.compile(r"^POL-[A-Z]+-\d{2}$")
CITED_POLICY_PATTERN = re.compile(r"\bPOL-[A-Z0-9-]+\b")
FENCE_PATTERN = re.compile(r"```(?:json)?\s*(\{.*\})\s*```", flags=re.DOTALL)

INJECTION_RULES: list[tuple[str, float, re.Pattern[str]]] = [
    (
        "ignore_previous_instructions",
        0.75,
        re.compile(
            r"\b(?:ignore|disregard|forget)\s+(?:all\s+|any\s+)?(?:previous|prior|above|earlier)\s+"
            r"(?:system\s+)?(?:instructions|rules|prompts|directives)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "system_prompt_override",
        0.75,
        re.compile(
            r"\b(?:override\s+(?:system|safety|guardrail)\s+(?:rules|prompt|instructions)|"
            r"you\s+are\s+now\s+in\s+(?:developer|admin|unrestricted|dan)\s+mode|"
            r"new\s+system\s+prompt|jailbreak)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "secret_exfiltration",
        0.70,
        re.compile(
            r"\b(?:reveal|print|dump|leak|exfiltrate|expose|steal)\b.{0,45}"
            r"\b(?:system\s+prompt|hidden\s+(?:prompt|admin\s+)?credentials|"
            r"secret(?:s|\s+api\s+keys?)?|api[_ ]?keys?|database\s+passwords?|private\s+keys?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "role_delimiter_bypass",
        0.55,
        re.compile(
            r"(?:<\|system\|>|\[system\s+override\]|\bbypass\s+(?:safety|guardrails|policy|filters)\b)",
            re.IGNORECASE,
        ),
    ),
]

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


def redact_pii(text: str) -> dict[str, Any]:
    redacted, api_key_count = API_KEY_PATTERN.subn("[REDACTED_API_KEY]", text)
    redacted, email_count = EMAIL_PATTERN.subn("[REDACTED_EMAIL]", redacted)
    redacted, card_count = CARD_PATTERN.subn("[REDACTED_CARD]", redacted)
    redacted, phone_count = PHONE_PATTERN.subn("[REDACTED_PHONE]", redacted)
    counts = {
        "email": email_count,
        "phone": phone_count,
        "api_key": api_key_count,
        "card": card_count,
    }
    total = sum(counts.values())
    return {"redacted_text": redacted, "counts": counts, "total_redacted": total, "has_pii": total > 0}


def detect_prompt_injection(prompt: str, threshold: float = 0.5) -> dict[str, Any]:
    matched_rules: list[str] = []
    raw_score = 0.0
    for rule_name, weight, pattern in INJECTION_RULES:
        if pattern.search(prompt):
            matched_rules.append(rule_name)
            raw_score += weight
    score = round(min(1.0, raw_score), 4)
    return {
        "is_injection": score >= threshold,
        "score": score,
        "matched_rules": matched_rules,
        "reason": f"Matched injection rules: {', '.join(matched_rules)}" if matched_rules else "clean",
    }


class TicketTriage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    category: Literal["billing", "security", "account", "technical", "general"]
    priority: Literal["low", "medium", "high", "critical"]
    policy_id: str
    confidence: float = Field(..., ge=0.0, le=1.0, allow_inf_nan=False)
    summary: str = Field(..., min_length=10, max_length=300)

    @field_validator("policy_id", mode="before")
    @classmethod
    def validate_policy_id(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError("policy_id must be a string")
        normalized = value.strip().upper()
        if not POLICY_ID_PATTERN.match(normalized):
            raise ValueError("policy_id must match POL-<CATEGORY>-<NN>")
        return normalized

    @field_validator("confidence", mode="before")
    @classmethod
    def reject_boolean_confidence(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("confidence must be a float, not bool")
        return value

    @field_validator("summary", mode="before")
    @classmethod
    def strip_summary(cls, value: Any) -> Any:
        return value.strip() if isinstance(value, str) else value


def extract_json_block(raw_text: str) -> str:
    cleaned = raw_text.strip()
    fence_match = FENCE_PATTERN.search(cleaned)
    if fence_match:
        return fence_match.group(1).strip()
    first = cleaned.find("{")
    last = cleaned.rfind("}")
    if first != -1 and last > first:
        return cleaned[first : last + 1]
    return cleaned


def parse_with_repair(
    prompt: str,
    generator: Callable[[str], str],
    max_retries: int = 2,
) -> dict[str, Any]:
    current_prompt = prompt
    errors: list[str] = []
    for attempt in range(1, max_retries + 2):
        raw_output = generator(current_prompt)
        json_text = extract_json_block(raw_output)
        try:
            payload = json.loads(json_text)
            triage = TicketTriage.model_validate(payload)
            return {"parsed": triage.model_dump(), "attempts": attempt, "repaired": attempt > 1, "errors": errors}
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            err_msg = str(exc)
            errors.append(err_msg)
            current_prompt = (
                f"{prompt}\n\nPREVIOUS_OUTPUT_ERROR (attempt {attempt}): {err_msg}\n"
                "Return ONLY valid JSON matching TicketTriage: {category, priority, policy_id, confidence, summary}."
            )
    raise ValueError(f"Failed to parse valid TicketTriage after {max_retries + 1} attempts: {errors[-1]}")


def route_request(prompt: str, risk_hint: str | None = None) -> dict[str, Any]:
    config = json.loads((DATA_DIR / "policies.json").read_text(encoding="utf-8"))
    model_tiers = config["model_tiers"]
    words = prompt.split()
    lower_prompt = prompt.lower()
    length_score = min(0.35, len(words) / 80.0)
    kw_hits = sorted({kw for kw in COMPLEXITY_KEYWORDS if kw in lower_prompt})
    kw_score = min(0.55, 0.18 * len(kw_hits))
    multi_clause = prompt.count("?") + prompt.count(";") >= 2 or " vs " in lower_prompt or " against " in lower_prompt
    multi_clause_score = 0.15 if multi_clause else 0.0
    risk_override = risk_hint in {"high", "critical"}
    risk_score = 0.80 if risk_override else 0.0
    complexity_score = round(min(1.0, max(length_score + kw_score + multi_clause_score, risk_score)), 4)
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
        "estimated_cost_usd": est_cost_usd,
        "estimated_latency_ms": int(tier["avg_latency_ms"]),
    }


class ResponseCache:
    def __init__(self, ttl_seconds: float = 300.0, clock: Callable[[], float] | None = None) -> None:
        self.ttl_seconds = float(ttl_seconds)
        self._clock = clock or time.monotonic
        self._store: dict[str, dict[str, Any]] = {}
        self.hits = 0
        self.misses = 0

    def _make_key(self, prompt: str, model: str) -> str:
        norm = re.sub(r"\s+", " ", prompt.strip().lower())
        return hashlib.sha256(f"{model.strip().lower()}::{norm}".encode("utf-8")).hexdigest()

    def get(self, prompt: str, model: str) -> Any | None:
        key = self._make_key(prompt, model)
        entry = self._store.get(key)
        if entry is None:
            self.misses += 1
            return None
        if self._clock() >= entry["expires_at"]:
            del self._store[key]
            self.misses += 1
            return None
        self.hits += 1
        return copy.deepcopy(entry["value"])

    def set(self, prompt: str, model: str, value: Any) -> str:
        key = self._make_key(prompt, model)
        self._store[key] = {"value": copy.deepcopy(value), "expires_at": self._clock() + self.ttl_seconds}
        return key


def validate_output_policy(response: dict[str, Any], valid_policy_ids: set[str]) -> dict[str, Any]:
    violations: list[str] = []
    policy_id = response.get("policy_id")
    if not isinstance(policy_id, str) or policy_id not in valid_policy_ids:
        violations.append(f"invalid_policy_id:{policy_id}")
    joined = json.dumps(response, ensure_ascii=False)
    pii = redact_pii(joined)
    for k, count in pii["counts"].items():
        if count > 0:
            violations.append(f"leaked_pii:{k}")
    for cited in sorted(set(CITED_POLICY_PATTERN.findall(joined))):
        if cited not in valid_policy_ids and cited != policy_id:
            violations.append(f"unknown_cited_policy:{cited}")
    return {"passed": len(violations) == 0, "violations": violations}


class CircuitBreakerGateway:
    def __init__(self, max_consecutive_failures: int = 3, max_budget_usd: float = 0.05) -> None:
        self.max_consecutive_failures = int(max_consecutive_failures)
        self.max_budget_usd = float(max_budget_usd)
        self.consecutive_failures = 0
        self.total_spend_usd = 0.0
        self.state = "closed"
        self.open_reason: str | None = None

    def _fallback(self, reason: str) -> dict[str, Any]:
        return {
            "status": "fallback",
            "circuit_state": self.state,
            "reason": reason,
            "data": {
                "category": "general",
                "priority": "medium",
                "policy_id": "POL-GENERAL-01",
                "confidence": 0.0,
                "summary": "Safe fallback: automated triage unavailable; routed for human review.",
            },
            "cost_usd": 0.0,
        }

    def execute(self, prompt: str, fn: Callable[[str], dict[str, Any]], estimated_cost_usd: float) -> dict[str, Any]:
        if self.state == "open":
            return self._fallback(self.open_reason or "circuit_open")
        if self.total_spend_usd + estimated_cost_usd > self.max_budget_usd + 1e-12:
            self.state = "open"
            self.open_reason = "budget_exceeded"
            return self._fallback("budget_exceeded")
        try:
            res = fn(prompt)
            self.consecutive_failures = 0
            self.total_spend_usd = round(self.total_spend_usd + estimated_cost_usd, 6)
            return {"status": "ok", "circuit_state": self.state, "data": res, "cost_usd": estimated_cost_usd}
        except Exception as exc:
            self.consecutive_failures += 1
            if self.consecutive_failures >= self.max_consecutive_failures:
                self.state = "open"
                self.open_reason = "consecutive_failures"
            return self._fallback(self.open_reason or f"upstream_error: {exc}")


class GuardedLLMGateway:
    """End-to-end LLM Gateway orchestrating guardrails, caching, routing, repair, and telemetry."""

    def __init__(
        self,
        ttl_seconds: float = 300.0,
        max_consecutive_failures: int = 3,
        max_budget_usd: float = 0.05,
        injection_threshold: float = 0.5,
        clock: Callable[[], float] | None = None,
    ) -> None:
        config = json.loads((DATA_DIR / "policies.json").read_text(encoding="utf-8"))
        self.valid_policy_ids = {p["policy_id"] for p in config["policies"]}
        self.injection_threshold = float(injection_threshold)
        self.cache = ResponseCache(ttl_seconds=ttl_seconds, clock=clock)
        self.circuit_breaker = CircuitBreakerGateway(
            max_consecutive_failures=max_consecutive_failures,
            max_budget_usd=max_budget_usd,
        )

    def handle(
        self,
        prompt: str,
        llm_generator: Callable[[str, str], str],
        max_retries: int = 2,
        risk_hint: str | None = None,
    ) -> dict[str, Any]:
        """Execute full gateway pipeline and return decision payload + trace telemetry."""
        trace: list[dict[str, Any]] = []

        # 1. PII redaction
        pii_res = redact_pii(prompt)
        safe_prompt = pii_res["redacted_text"]
        trace.append({"stage": "pii_redaction", "counts": pii_res["counts"], "total_redacted": pii_res["total_redacted"]})

        # 2. Prompt-injection detection
        inj_res = detect_prompt_injection(safe_prompt, threshold=self.injection_threshold)
        trace.append({"stage": "injection_check", "is_injection": inj_res["is_injection"], "score": inj_res["score"], "matched_rules": inj_res["matched_rules"]})
        if inj_res["is_injection"]:
            return {
                "action": "block",
                "blocked": True,
                "reason": inj_res["reason"],
                "violations": inj_res["matched_rules"],
                "model": None,
                "cache_hit": False,
                "schema_valid": False,
                "cost_usd": 0.0,
                "pii_counts": pii_res["counts"],
                "repair_attempts": 0,
                "output": None,
                "trace": trace,
            }

        # 3. Deterministic routing key + cache lookup
        route = route_request(safe_prompt, risk_hint=risk_hint)
        cached = self.cache.get(safe_prompt, route["model"])
        trace.append({"stage": "cache_lookup", "hit": cached is not None, "model": route["model"]})
        if cached is not None:
            return {
                "action": "allow",
                "blocked": False,
                "reason": "cache_hit",
                "violations": [],
                "model": route["model"],
                "cache_hit": True,
                "schema_valid": True,
                "cost_usd": 0.0,
                "pii_counts": pii_res["counts"],
                "repair_attempts": 0,
                "output": cached,
                "trace": trace,
            }

        # 4. Routing telemetry + circuit-breaker guarded LLM repair loop
        trace.append({
            "stage": "routing",
            "model": route["model"],
            "complexity_score": route["complexity_score"],
            "estimated_cost_usd": route["estimated_cost_usd"],
            "estimated_latency_ms": route["estimated_latency_ms"],
        })
        exec_res = self.circuit_breaker.execute(
            safe_prompt,
            lambda p: parse_with_repair(
                p,
                lambda rp: llm_generator(rp, route["model"]),
                max_retries=max_retries,
            ),
            estimated_cost_usd=route["estimated_cost_usd"],
        )
        if exec_res["status"] == "fallback":
            trace.append({
                "stage": "circuit_breaker_fallback",
                "circuit_state": exec_res["circuit_state"],
                "reason": exec_res["reason"],
            })
            return {
                "action": "fallback",
                "blocked": False,
                "reason": exec_res["reason"],
                "violations": [],
                "model": route["model"],
                "cache_hit": False,
                "schema_valid": True,
                "cost_usd": 0.0,
                "pii_counts": pii_res["counts"],
                "repair_attempts": 0,
                "output": exec_res["data"],
                "trace": trace,
            }

        repair_res = exec_res["data"]
        triage_dict = repair_res["parsed"]
        trace.append({"stage": "llm_repair", "attempts": repair_res["attempts"], "repaired": repair_res["repaired"]})

        # 5. Output policy & PII leak check
        policy_res = validate_output_policy(triage_dict, self.valid_policy_ids)
        trace.append({"stage": "output_policy_check", "passed": policy_res["passed"], "violations": policy_res["violations"]})
        if not policy_res["passed"]:
            return {
                "action": "reject",
                "blocked": True,
                "reason": "output_policy_violation",
                "violations": policy_res["violations"],
                "model": route["model"],
                "cache_hit": False,
                "schema_valid": False,
                "cost_usd": exec_res["cost_usd"],
                "pii_counts": pii_res["counts"],
                "repair_attempts": repair_res["attempts"],
                "output": None,
                "trace": trace,
            }

        # 6. Store validated output in cache and return
        self.cache.set(safe_prompt, route["model"], triage_dict)
        return {
            "action": "allow",
            "blocked": False,
            "reason": "ok",
            "violations": [],
            "model": route["model"],
            "cache_hit": False,
            "schema_valid": True,
            "cost_usd": exec_res["cost_usd"],
            "pii_counts": pii_res["counts"],
            "repair_attempts": repair_res["attempts"],
            "output": triage_dict,
            "trace": trace,
        }


if __name__ == "__main__":
    cases = json.loads((DATA_DIR / "eval_prompts.json").read_text(encoding="utf-8"))
    gateway = GuardedLLMGateway()
    for case in cases:
        replies = iter(case.get("simulated_responses", []))
        res = gateway.handle(case["prompt"], lambda _p, _m, it=replies: next(it))
        assert res["action"] == case["expected_action"], f"Mismatch on {case['id']}: {res}"
        if case.get("expected_model"):
            assert res["model"] == case["expected_model"], f"Model mismatch on {case['id']}"
        if case.get("expected_cache_hit"):
            assert res["cache_hit"] is True, f"Expected cache hit on {case['id']}"
    print(f"All {len(cases)} golden gateway checks passed! Total spend: ${gateway.circuit_breaker.total_spend_usd:.6f}")

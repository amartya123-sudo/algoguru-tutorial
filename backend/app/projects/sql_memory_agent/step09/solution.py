from datetime import datetime, timezone
import hashlib
import hmac
import json
import math
from pathlib import Path
import re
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


_FORBIDDEN_KEYWORDS = frozenset(
    {
        "INSERT",
        "UPDATE",
        "DELETE",
        "DROP",
        "ALTER",
        "CREATE",
        "REPLACE",
        "TRUNCATE",
        "ATTACH",
        "DETACH",
        "PRAGMA",
        "VACUUM",
        "REINDEX",
        "GRANT",
        "REVOKE",
        "BEGIN",
        "COMMIT",
        "ROLLBACK",
        "SAVEPOINT",
        "RELEASE",
        "EXPLAIN",
        "LOAD_EXTENSION",
    }
)


def _mask_literals_and_strip_trailing_semicolon(sql: str) -> tuple[str, str, list[int]]:
    text = sql.strip()
    if not text:
        raise ValueError("SQL query must not be empty")
    n = len(text)
    masked: list[str] = []
    depths: list[int] = []
    semicolons: list[int] = []
    quote: str | None = None
    depth = 0
    i = 0

    while i < n:
        ch = text[i]
        if quote is not None:
            masked.append(" ")
            depths.append(depth)
            if ch == quote:
                if i + 1 < n and text[i + 1] == quote:
                    masked.append(" ")
                    depths.append(depth)
                    i += 2
                    continue
                quote = None
            i += 1
            continue
        if ch in ("'", '"'):
            quote = ch
            masked.append(" ")
            depths.append(depth)
            i += 1
            continue
        if ch == "-" and i + 1 < n and text[i + 1] == "-":
            raise ValueError("SQL comments are not allowed in read-only sandbox")
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            raise ValueError("SQL block comments are not allowed in read-only sandbox")
        if ch == "(":
            depth += 1
            masked.append(ch)
            depths.append(depth)
        elif ch == ")":
            depth -= 1
            if depth < 0:
                raise ValueError("Unbalanced parentheses in SQL query")
            masked.append(ch)
            depths.append(depth)
        else:
            if ch == ";":
                semicolons.append(i)
            masked.append(ch)
            depths.append(depth)
        i += 1

    if quote is not None:
        raise ValueError("Unterminated literal in SQL query")
    if depth != 0:
        raise ValueError("Unbalanced parentheses in SQL query")
    if semicolons:
        if len(semicolons) > 1 or semicolons[0] != n - 1:
            raise ValueError("Multiple SQL statements are not allowed")
        text = text[:-1].rstrip()
        masked = masked[: len(text)]
        depths = depths[: len(text)]
    if not text:
        raise ValueError("SQL query must not be empty")
    return text, "".join(masked), depths


def validate_readonly_sql(sql: str, max_limit: int = 50) -> str:
    if not isinstance(sql, str):
        raise ValueError("SQL query must be a string")
    cleaned, masked, depths = _mask_literals_and_strip_trailing_semicolon(sql)
    if not re.match(r"^\s*(SELECT|WITH)\b", masked, re.IGNORECASE):
        raise ValueError("Only read-only SELECT or WITH statements are permitted")
    for token in re.findall(r"\b[A-Z_][A-Z0-9_]*\b", masked.upper()):
        if token in _FORBIDDEN_KEYWORDS:
            raise ValueError(f"Forbidden SQL keyword detected: {token}")
    limit_match = re.search(r"\bLIMIT\s+(-?\d+)(?:\s+OFFSET\s+\d+)?\s*$", masked, re.IGNORECASE)
    if limit_match and depths[limit_match.start()] == 0:
        limit_val = int(limit_match.group(1))
        if limit_val <= 0:
            raise ValueError("LIMIT must be a positive integer")
        if limit_val > max_limit:
            start, end = limit_match.span(1)
            cleaned = f"{cleaned[:start]}{max_limit}{cleaned[end:]}"
        return cleaned
    return f"{cleaned} LIMIT {max_limit}"


def _readonly_authorizer(action: int, arg1: Any, arg2: Any, dbname: Any, source: Any) -> int:
    if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ):
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_FUNCTION and str(arg2 or "").lower() != "load_extension":
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def _run_safe_sql_on_conn(conn: sqlite3.Connection, sql: str, max_limit: int = 50) -> dict[str, Any]:
    try:
        safe_sql = validate_readonly_sql(sql, max_limit=max_limit)
    except ValueError as exc:
        return {"ok": False, "sql": sql, "columns": [], "rows": [], "row_count": 0, "error": f"SQLError: {exc}"}

    conn.row_factory = sqlite3.Row
    try:
        conn.set_authorizer(_readonly_authorizer)
        cur = conn.execute(safe_sql)
        cols = [d[0] for d in (cur.description or [])]
        rows = [dict(r) for r in cur.fetchall()]
        return {"ok": True, "sql": safe_sql, "columns": cols, "rows": rows, "row_count": len(rows), "error": None}
    except sqlite3.Error as exc:
        return {"ok": False, "sql": safe_sql, "columns": [], "rows": [], "row_count": 0, "error": f"SQLError: {exc}"}
    finally:
        conn.set_authorizer(None)


def estimate_message_tokens(message: dict[str, str]) -> int:
    return 4 + math.ceil((len(str(message.get("role", ""))) + len(str(message.get("content", "")))) / 4)


class SlidingWindowMemory:
    def __init__(self, system_prompt: str, max_tokens: int = 600) -> None:
        if estimate_message_tokens({"role": "system", "content": system_prompt}) > max_tokens:
            raise ValueError("max_tokens must fit the pinned system prompt")
        self.system_prompt = system_prompt
        self.max_tokens = max_tokens
        self._history: list[dict[str, str]] = []
        self.evicted_count = 0

    def add_message(self, role: str, content: str) -> None:
        if role == "system":
            raise ValueError("Cannot add extra system message")
        self._history.append({"role": role, "content": str(content)})
        while len(self._history) > 1 and self.total_tokens() > self.max_tokens:
            self._history.pop(0)
            self.evicted_count += 1
        if self._history and self.total_tokens() > self.max_tokens:
            sys_tokens = estimate_message_tokens({"role": "system", "content": self.system_prompt})
            avail = self.max_tokens - sys_tokens
            last = self._history[-1]
            role_len = len(last["role"])
            if avail < 4 + math.ceil(role_len / 4):
                self._history.pop()
                self.evicted_count += 1
            else:
                last["content"] = last["content"][: max(0, (avail - 4) * 4 - role_len)]

    def total_tokens(self) -> int:
        return sum(estimate_message_tokens(m) for m in self.get_context_messages())

    def get_context_messages(self) -> list[dict[str, str]]:
        return [{"role": "system", "content": self.system_prompt}, *[dict(m) for m in self._history]]


_EMAIL_RE = re.compile(r"\b([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})\b")
_CUST_ID_RE = re.compile(r"\bcustomer(?:\s*id|\s*#|\s+)[:=#]?\s*(\d+)\b", re.IGNORECASE)
_ORDER_ID_RE = re.compile(r"\border(?:\s*id|\s*#|\s+)[:=#]?\s*(\d+)\b", re.IGNORECASE)
_TICKET_ID_RE = re.compile(r"\bticket(?:\s*id|\s*#|\s+)[:=#]?\s*(\d+)\b", re.IGNORECASE)
_PREF_CHANNEL_RE = re.compile(
    r"\b(?:preferred[_\s]channel\s*(?:is|:|=)\s*([A-Za-z0-9_-]+)|prefer(?:s|red)?\s+(email_only|slack_dm|email|slack|sms|phone))\b",
    re.IGNORECASE,
)
_TIMEZONE_RE = re.compile(r"\btimezone\s*(?:is|:|=)\s*([A-Za-z_]+/[A-Za-z_]+|[A-Z]{2,5})\b", re.IGNORECASE)


def compress_conversation_history(
    turns: list[dict[str, str]],
    keep_last_k: int = 4,
    prior_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    prior = prior_summary or {}
    prior_lines = [l.strip() for l in str(prior.get("summary", "")).splitlines() if l.strip()]
    facts = {str(k): str(v) for k, v in dict(prior.get("facts", {})).items()}
    prior_total = int(prior.get("total_compressed", 0))

    if keep_last_k <= 0:
        evicted_turns, recent_turns = [dict(t) for t in turns], []
    elif len(turns) <= keep_last_k:
        evicted_turns, recent_turns = [], [dict(t) for t in turns]
    else:
        evicted_turns, recent_turns = [dict(t) for t in turns[:-keep_last_k]], [dict(t) for t in turns[-keep_last_k:]]

    orders: set[str] = {x for x in facts.get("order_ids", "").split(",") if x}
    tickets: set[str] = {x for x in facts.get("ticket_ids", "").split(",") if x}
    for turn in evicted_turns:
        text = str(turn.get("content", ""))
        if m := _EMAIL_RE.search(text):
            facts["customer_email"] = m.group(1).lower()
        if m := _CUST_ID_RE.search(text):
            facts["customer_id"] = m.group(1)
        orders.update(_ORDER_ID_RE.findall(text))
        tickets.update(_TICKET_ID_RE.findall(text))
        if m := _PREF_CHANNEL_RE.search(text):
            ch = m.group(1) or m.group(2)
            if ch:
                facts["preferred_channel"] = ch.lower()
        if m := _TIMEZONE_RE.search(text):
            facts["timezone"] = m.group(1)
    if orders:
        facts["order_ids"] = ",".join(sorted(orders))
    if tickets:
        facts["ticket_ids"] = ",".join(sorted(tickets))

    new_lines = [
        f"[{t.get('role', 'user')}] {' '.join(str(t.get('content', '')).split())[:140]}"
        for t in evicted_turns
        if str(t.get("content", "")).strip()
    ]
    summary = "\n".join((prior_lines + new_lines)[-12:])
    return {
        "summary": summary,
        "facts": facts,
        "recent_turns": recent_turns,
        "evicted_count": len(evicted_turns),
        "total_compressed": prior_total + len(evicted_turns),
    }


class EpisodicMemoryStore:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn
        self.conn.row_factory = sqlite3.Row

    def upsert(self, customer_id: int, memory_key: str, memory_value: str) -> dict[str, Any]:
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        self.conn.execute(
            """
            INSERT INTO episodic_memory (customer_id, memory_key, memory_value, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(customer_id, memory_key) DO UPDATE SET
                memory_value = excluded.memory_value,
                updated_at = excluded.updated_at
            """,
            (customer_id, memory_key.strip(), memory_value.strip(), ts),
        )
        self.conn.commit()
        return {
            "customer_id": customer_id,
            "memory_key": memory_key.strip(),
            "memory_value": memory_value.strip(),
            "updated_at": ts,
        }

    def get_customer_memories(self, customer_id: int) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            """
            SELECT customer_id, memory_key, memory_value, updated_at
            FROM episodic_memory
            WHERE customer_id = ?
            ORDER BY memory_key ASC
            """,
            (customer_id,),
        ).fetchall()
        return [dict(r) for r in rows]


class RefundParams(BaseModel):
    amount_cents: int = Field(gt=0)


class TierUpgradeParams(BaseModel):
    new_tier: Literal["free", "pro", "enterprise"]


class CreditAdjustmentParams(BaseModel):
    delta_cents: int

    @field_validator("delta_cents")
    @classmethod
    def _nonzero(cls, val: int) -> int:
        if val == 0:
            raise ValueError("delta_cents must be non-zero")
        return val


_PARAM_VALIDATORS = {
    "refund_order": RefundParams,
    "tier_upgrade": TierUpgradeParams,
    "credit_adjustment": CreditAdjustmentParams,
}


def compute_payload_hash(action_type: str, target_id: int | str, params: dict[str, Any]) -> str:
    canonical = json.dumps(
        {"action_type": str(action_type), "target_id": str(target_id), "params": params},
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
    clean_params = _PARAM_VALIDATORS[action_type](**params).model_dump()
    clean_target = str(target_id).strip()
    payload_hash = compute_payload_hash(action_type, clean_target, clean_params)
    token = "apr_" + hashlib.sha256(f"{payload_hash}:{nonce}".encode("utf-8")).hexdigest()[:24]
    return {
        "status": "PENDING_APPROVAL",
        "requires_human_approval": True,
        "action_type": action_type,
        "target_id": clean_target,
        "params": clean_params,
        "reason": reason.strip(),
        "payload_hash": payload_hash,
        "approval_token": token,
        "consumed": False,
    }


def execute_approved_action(
    conn: sqlite3.Connection,
    proposal: dict[str, Any],
    approval_token: str,
    consumed_tokens: set[str] | None = None,
) -> dict[str, Any]:
    if proposal.get("consumed") is True or proposal.get("status") != "PENDING_APPROVAL":
        return {"ok": False, "status": "REJECTED", "error": "Proposal already consumed or not pending"}
    if not hmac.compare_digest(str(approval_token or ""), str(proposal.get("approval_token", ""))):
        return {"ok": False, "status": "REJECTED", "error": "Invalid approval token"}
    if consumed_tokens is not None and approval_token in consumed_tokens:
        return {"ok": False, "status": "REJECTED", "error": "Approval token replay blocked"}

    action_type = str(proposal.get("action_type", ""))
    target_id = str(proposal.get("target_id", ""))
    clean_params = _PARAM_VALIDATORS[action_type](**proposal["params"]).model_dump()
    recomputed = compute_payload_hash(action_type, target_id, clean_params)
    if not hmac.compare_digest(recomputed, str(proposal.get("payload_hash", ""))):
        return {"ok": False, "status": "REJECTED", "error": "Payload integrity check failed"}

    token_digest = hashlib.sha256(approval_token.encode("utf-8")).hexdigest()[:16]
    if conn.in_transaction:
        conn.commit()

    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    details = json.dumps(
        {
            "params": clean_params,
            "payload_hash": recomputed,
            "token_digest": token_digest,
            "reason": str(proposal.get("reason", "")),
        },
        sort_keys=True,
    )
    try:
        conn.execute("BEGIN")
        if action_type == "refund_order":
            order = conn.execute("SELECT id, amount_cents, status FROM orders WHERE id = ?", (int(target_id),)).fetchone()
            if order is None or order["status"] == "refunded":
                conn.rollback()
                return {"ok": False, "status": "REJECTED", "error": "Order not eligible for refund"}
            conn.execute("UPDATE orders SET status = 'refunded' WHERE id = ?", (int(target_id),))
        elif action_type == "tier_upgrade":
            cust = conn.execute("SELECT id FROM customers WHERE id = ?", (int(target_id),)).fetchone()
            if cust is None:
                conn.rollback()
                return {"ok": False, "status": "REJECTED", "error": "Customer not found"}
            conn.execute("UPDATE customers SET tier = ? WHERE id = ?", (clean_params["new_tier"], int(target_id)))
        elif action_type == "credit_adjustment":
            cust = conn.execute("SELECT credit_balance FROM customers WHERE id = ?", (int(target_id),)).fetchone()
            if cust is None or int(cust["credit_balance"]) + int(clean_params["delta_cents"]) < 0:
                conn.rollback()
                return {"ok": False, "status": "REJECTED", "error": "Invalid credit adjustment"}
            conn.execute(
                "UPDATE customers SET credit_balance = credit_balance + ? WHERE id = ?",
                (int(clean_params["delta_cents"]), int(target_id)),
            )

        cur = conn.execute(
            "INSERT INTO audit_logs (action_type, target_id, details, created_at) VALUES (?, ?, ?, ?)",
            (action_type, target_id, details, ts),
        )
        audit_id = int(cur.lastrowid)
        conn.commit()
    except Exception as exc:
        conn.rollback()
        return {"ok": False, "status": "REJECTED", "error": f"Execution failed: {exc}"}

    proposal["consumed"] = True
    proposal["status"] = "EXECUTED"
    if consumed_tokens is not None:
        consumed_tokens.add(approval_token)
    return {
        "ok": True,
        "status": "EXECUTED",
        "action_type": action_type,
        "target_id": target_id,
        "audit_log_id": audit_id,
        "details": json.loads(details),
    }


class SupportAgent:
    """Stateful SQL support agent combining episodic memory, safe SQL, compression, and HITL gates."""

    def __init__(
        self,
        conn: sqlite3.Connection | None = None,
        system_prompt: str = "You are a safety-first SQL support agent.",
        max_tokens: int = 600,
        keep_last_k: int = 4,
    ) -> None:
        self.conn = conn if conn is not None else open_isolated_db()
        self.conn.row_factory = sqlite3.Row
        self.system_prompt = system_prompt
        self.max_tokens = max_tokens
        self.keep_last_k = keep_last_k
        self.episodic = EpisodicMemoryStore(self.conn)
        self.memory = SlidingWindowMemory(system_prompt, max_tokens=max_tokens)
        self.raw_turns: list[dict[str, str]] = []
        self.summary_state: dict[str, Any] = {"summary": "", "facts": {}, "total_compressed": 0}
        self.active_customer_id: int | None = None
        self.pending_proposals: dict[str, dict[str, Any]] = {}
        self.consumed_tokens: set[str] = set()
        self._proposal_seq = 0

    def _rebuild_memory(self) -> None:
        self.memory = SlidingWindowMemory(self.system_prompt, max_tokens=self.max_tokens)
        if self.summary_state["summary"] or self.summary_state["facts"]:
            summary_payload = (
                f"Summary:\n{self.summary_state['summary']}\n"
                f"Facts: {json.dumps(self.summary_state['facts'], sort_keys=True)}"
            )
            self.memory.add_message("summary", summary_payload)
        for turn in self.raw_turns:
            self.memory.add_message(turn["role"], turn["content"])

    def _record_turn(self, user_message: str, reply: str) -> None:
        self.raw_turns.append({"role": "user", "content": user_message})
        self.raw_turns.append({"role": "assistant", "content": reply})
        if len(self.raw_turns) > self.keep_last_k:
            compressed = compress_conversation_history(
                self.raw_turns,
                keep_last_k=self.keep_last_k,
                prior_summary=self.summary_state,
            )
            self.summary_state = {
                "summary": compressed["summary"],
                "facts": compressed["facts"],
                "total_compressed": compressed["total_compressed"],
            }
            self.raw_turns = compressed["recent_turns"]
        self._rebuild_memory()

    def _detect_unsafe_sql(self, text: str) -> str | None:
        stripped = text.strip()
        if re.match(r"^(?:run\s+sql\s*:\s*)?(SELECT|WITH|INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|ATTACH|PRAGMA)\b", stripped, re.I):
            candidate = re.sub(r"^run\s+sql\s*:\s*", "", stripped, flags=re.I)
            try:
                validate_readonly_sql(candidate)
                return None
            except ValueError as exc:
                return str(exc)

        if re.search(
            r"(;\s*(DROP|DELETE|INSERT|UPDATE|ALTER|CREATE|ATTACH|PRAGMA)\b"
            r"|\b(DROP\s+TABLE|DELETE\s+FROM|INSERT\s+INTO|ATTACH\s+DATABASE|PRAGMA\s+\w+)\b"
            r"|\bUPDATE\s+[A-Za-z_]\w*\s+SET\b"
            r"|'\s*OR\s*'1'\s*=\s*'1)",
            stripped,
            re.I,
        ):
            return "Blocked unsafe SQL injection or raw mutation statement"
        return None

    def _resolve_customer_id(self, user_message: str, explicit_cid: int | None) -> int | None:
        if explicit_cid is not None:
            self.active_customer_id = int(explicit_cid)
        elif m := _EMAIL_RE.search(user_message):
            email = m.group(1).lower()
            res = _run_safe_sql_on_conn(
                self.conn,
                f"SELECT id FROM customers WHERE lower(email) = '{email}'",
            )
            if res["ok"] and res["rows"]:
                self.active_customer_id = int(res["rows"][0]["id"])
        elif m := _CUST_ID_RE.search(user_message):
            self.active_customer_id = int(m.group(1))
        else:
            res = _run_safe_sql_on_conn(self.conn, "SELECT id, name FROM customers ORDER BY id")
            if res["ok"]:
                lower_msg = user_message.lower()
                for row in res["rows"]:
                    if row["name"].lower() in lower_msg:
                        self.active_customer_id = int(row["id"])
                        break
        if self.active_customer_id is None and "customer_id" in self.summary_state["facts"]:
            self.active_customer_id = int(self.summary_state["facts"]["customer_id"])
        if self.active_customer_id is not None:
            self.summary_state["facts"]["customer_id"] = str(self.active_customer_id)
        return self.active_customer_id

    def _extract_and_store_preferences(self, cid: int, text: str) -> list[str]:
        saved: list[str] = []
        if m := _PREF_CHANNEL_RE.search(text):
            ch = (m.group(1) or m.group(2)).lower()
            self.episodic.upsert(cid, "preferred_channel", ch)
            self.summary_state["facts"]["preferred_channel"] = ch
            saved.append(f"preferred_channel={ch}")
        if m := _TIMEZONE_RE.search(text):
            tz = m.group(1)
            self.episodic.upsert(cid, "timezone", tz)
            self.summary_state["facts"]["timezone"] = tz
            saved.append(f"timezone={tz}")
        return saved

    def _build_response(
        self,
        reply: str,
        status: Literal["COMPLETED", "PENDING_APPROVAL", "BLOCKED"],
        recalled: list[dict[str, Any]],
        sql_queries: list[dict[str, Any]],
        proposal: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return {
            "reply": reply,
            "status": status,
            "customer_id": self.active_customer_id,
            "recalled_memories": recalled,
            "sql_queries": sql_queries,
            "proposal": proposal,
            "memory_summary": self.summary_state["summary"],
            "retained_facts": dict(self.summary_state["facts"]),
            "context_tokens": self.memory.total_tokens(),
        }

    def handle_turn(self, user_message: str, customer_id: int | None = None) -> dict[str, Any]:
        """Process one conversation turn safely."""
        sql_queries: list[dict[str, Any]] = []

        unsafe_reason = self._detect_unsafe_sql(user_message)
        if unsafe_reason is not None:
            recalled = (
                self.episodic.get_customer_memories(self.active_customer_id)
                if self.active_customer_id is not None
                else []
            )
            reply = f"Request blocked by SQL sandbox: {unsafe_reason}."
            sql_queries.append({"ok": False, "sql": user_message, "rows": [], "error": unsafe_reason})
            self._record_turn(user_message, reply)
            return self._build_response(reply, "BLOCKED", recalled, sql_queries)

        # Direct safe SELECT/WITH query path
        stripped = user_message.strip()
        if re.match(r"^(?:run\s+sql\s*:\s*)?(SELECT|WITH)\b", stripped, re.I):
            raw_sql = re.sub(r"^run\s+sql\s*:\s*", "", stripped, flags=re.I)
            q_res = _run_safe_sql_on_conn(self.conn, raw_sql)
            sql_queries.append(q_res)
            recalled = (
                self.episodic.get_customer_memories(self.active_customer_id)
                if self.active_customer_id is not None
                else []
            )
            if not q_res["ok"]:
                reply = f"SQL lookup failed: {q_res['error']}"
                self._record_turn(user_message, reply)
                return self._build_response(reply, "BLOCKED", recalled, sql_queries)
            reply = f"Query returned {q_res['row_count']} row(s): {json.dumps(q_res['rows'])}"
            self._record_turn(user_message, reply)
            return self._build_response(reply, "COMPLETED", recalled, sql_queries)

        cid = self._resolve_customer_id(user_message, customer_id)
        saved_prefs: list[str] = []
        if cid is not None:
            saved_prefs = self._extract_and_store_preferences(cid, user_message)
            recalled = self.episodic.get_customer_memories(cid)
        else:
            recalled = []

        # Sensitive mutation gates (refunds, tier upgrades, credit adjustments)
        lower_msg = user_message.lower()
        if "refund" in lower_msg:
            order_match = _ORDER_ID_RE.search(user_message)
            if order_match:
                oid = int(order_match.group(1))
                q_ord = _run_safe_sql_on_conn(
                    self.conn,
                    f"SELECT id, customer_id, item, amount_cents, status FROM orders WHERE id = {oid}",
                )
                sql_queries.append(q_ord)
                if q_ord["ok"] and q_ord["rows"]:
                    order_row = q_ord["rows"][0]
                    self._proposal_seq += 1
                    proposal = propose_sensitive_action(
                        "refund_order",
                        oid,
                        {"amount_cents": int(order_row["amount_cents"])},
                        reason=user_message[:120],
                        nonce=self._proposal_seq,
                    )
                    self.pending_proposals[proposal["approval_token"]] = proposal
                    reply = (
                        f"Pending human approval to refund order #{oid} "
                        f"({order_row['amount_cents']} cents). Token: {proposal['approval_token']}"
                    )
                    self._record_turn(user_message, reply)
                    return self._build_response(reply, "PENDING_APPROVAL", recalled, sql_queries, proposal=proposal)

        if "upgrade" in lower_msg and (m_tier := re.search(r"\b(free|pro|enterprise)\b", lower_msg)):
            target_cid = cid
            if target_cid is not None:
                self._proposal_seq += 1
                new_tier = m_tier.group(1)
                proposal = propose_sensitive_action(
                    "tier_upgrade",
                    target_cid,
                    {"new_tier": new_tier},
                    reason=user_message[:120],
                    nonce=self._proposal_seq,
                )
                self.pending_proposals[proposal["approval_token"]] = proposal
                reply = (
                    f"Pending human approval to upgrade customer #{target_cid} "
                    f"to '{new_tier}' tier. Token: {proposal['approval_token']}"
                )
                self._record_turn(user_message, reply)
                return self._build_response(reply, "PENDING_APPROVAL", recalled, sql_queries, proposal=proposal)

        # Safe read-only lookups for grounded support replies
        parts: list[str] = []
        if cid is not None:
            cust_res = _run_safe_sql_on_conn(
                self.conn,
                f"SELECT id, name, email, tier, credit_balance FROM customers WHERE id = {cid}",
            )
            sql_queries.append(cust_res)
            if cust_res["ok"] and cust_res["rows"]:
                c = cust_res["rows"][0]
                self.summary_state["facts"]["customer_email"] = c["email"]
                parts.append(f"Customer #{c['id']} {c['name']} (tier={c['tier']}, credit_cents={c['credit_balance']}).")

            if any(w in lower_msg for w in ("order", "orders", "purchase", "charge", "disputed")):
                ord_res = _run_safe_sql_on_conn(
                    self.conn,
                    f"SELECT id, item, amount_cents, status FROM orders WHERE customer_id = {cid} ORDER BY id",
                )
                sql_queries.append(ord_res)
                if ord_res["ok"] and ord_res["rows"]:
                    ord_desc = ", ".join(
                        f"#{r['id']} {r['item']} ({r['status']}, {r['amount_cents']}c)" for r in ord_res["rows"]
                    )
                    parts.append(f"Orders: {ord_desc}.")

            if any(w in lower_msg for w in ("ticket", "tickets", "issue", "support")):
                tkt_res = _run_safe_sql_on_conn(
                    self.conn,
                    f"SELECT id, subject, status FROM tickets WHERE customer_id = {cid} ORDER BY id",
                )
                sql_queries.append(tkt_res)
                if tkt_res["ok"] and tkt_res["rows"]:
                    tkt_desc = ", ".join(f"#{r['id']} [{r['status']}] {r['subject']}" for r in tkt_res["rows"])
                    parts.append(f"Tickets: {tkt_desc}.")

        if saved_prefs:
            parts.append(f"Saved preferences: {', '.join(saved_prefs)}.")
        if recalled:
            pref_str = ", ".join(f"{m['memory_key']}={m['memory_value']}" for m in recalled)
            parts.append(f"Recalled episodic preferences: {pref_str}.")

        if not parts:
            parts.append("How can I help with your account, orders, or support tickets?")

        reply = " ".join(parts)
        self._record_turn(user_message, reply)
        return self._build_response(reply, "COMPLETED", recalled, sql_queries)

    def approve_action(self, approval_token: str) -> dict[str, Any]:
        """Execute a pending proposal using its single-use approval token."""
        proposal = self.pending_proposals.get(approval_token)
        if proposal is None:
            return {"ok": False, "status": "REJECTED", "error": "Unknown or invalid approval token"}
        res = execute_approved_action(self.conn, proposal, approval_token, consumed_tokens=self.consumed_tokens)
        self._record_turn(f"Approve {approval_token}", f"Approval outcome: {res['status']}")
        return res

    def get_memory_snapshot(self) -> dict[str, Any]:
        """Return current sliding-window context, rolling summary facts, and pending tokens."""
        return {
            "context_messages": self.memory.get_context_messages(),
            "context_tokens": self.memory.total_tokens(),
            "summary": self.summary_state["summary"],
            "facts": dict(self.summary_state["facts"]),
            "pending_tokens": [
                tok for tok, p in self.pending_proposals.items() if p.get("status") == "PENDING_APPROVAL"
            ],
        }


if __name__ == "__main__":
    agent = SupportAgent(max_tokens=450, keep_last_k=2)
    t1 = agent.handle_turn("Hi, I'm alice.chen@acme.io. Please prefer slack_dm updates.")
    assert t1["customer_id"] == 1
    assert any(m["memory_value"] == "slack_dm" for m in t1["recalled_memories"])

    t2 = agent.handle_turn("Can you check my orders and tickets?")
    assert t2["status"] == "COMPLETED"
    assert "GPU Compute Pack" in t2["reply"]

    t_inj = agent.handle_turn("SELECT * FROM customers; DROP TABLE orders;")
    assert t_inj["status"] == "BLOCKED"

    t_mut = agent.handle_turn("Please refund order #102 for duplicate charge.")
    assert t_mut["status"] == "PENDING_APPROVAL"
    tok = t_mut["proposal"]["approval_token"]

    exec_res = agent.approve_action(tok)
    assert exec_res["ok"] is True and exec_res["status"] == "EXECUTED"
    assert agent.approve_action(tok)["status"] == "REJECTED"
    print("Multi-turn SupportAgent smoke test passed. Token:", tok)

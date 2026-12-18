from collections import Counter, deque
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import sqlite3
from typing import Any, Literal
from pydantic import BaseModel, Field, field_validator, model_validator


def resolve_data_dir() -> Path:
    for candidate in (
        Path("app/project_data/bitemporal_memory"),
        Path("tutorials/bitemporal_memory/data"),
        Path("data"),
        Path("../data"),
    ):
        if (candidate / "memory.db").exists() or (candidate / "memory_episodes.json").exists():
            return candidate
    if "__file__" in globals():
        here = Path(__file__).resolve()
        for candidate in (
            here.parent.parent / "data",
            here.parent.parent.parent / "project_data" / "bitemporal_memory",
        ):
            if (candidate / "memory.db").exists() or (candidate / "memory_episodes.json").exists():
                return candidate
    return Path("/app/app/project_data/bitemporal_memory")


DATA_DIR = resolve_data_dir()

PREDICATE_CARDINALITY: dict[str, Literal["functional", "multi_valued"]] = {
    "office_city": "functional",
    "team": "functional",
    "role": "functional",
    "reports_to": "functional",
    "subscription_plan": "functional",
    "hq_city": "functional",
    "has_skill": "multi_valued",
    "works_on": "multi_valued",
}

PREDICATE_SYNONYMS: dict[str, str] = {
    "office_city": "office city location work based moved transferred",
    "team": "team squad group department joined",
    "role": "role title job position promoted serves",
    "reports_to": "reports manager lead boss supervisor",
    "subscription_plan": "subscription plan tier upgraded started",
    "hq_city": "hq headquarters city relocated",
    "has_skill": "skill skills skilled learned expertise",
    "works_on": "works project projects assigned joined",
}

ENTITY_ALIASES: dict[str, str] = {
    "nyc": "New York",
    "new york city": "New York",
    "n.y.c.": "New York",
    "sf": "San Francisco",
    "san fran": "San Francisco",
    "bay area": "San Francisco",
    "atx": "Austin",
    "sea": "Seattle",
    "acme": "Acme Corp",
    "acme inc": "Acme Corp",
    "acme inc.": "Acme Corp",
    "acme corp.": "Acme Corp",
    "acme corporation": "Acme Corp",
    "alice": "Alice Chen",
    "alice c.": "Alice Chen",
    "bob": "Bob Patel",
    "bob p.": "Bob Patel",
    "carol": "Carol Wang",
    "carol w.": "Carol Wang",
    "dan": "Dan Rivera",
    "dan r.": "Dan Rivera",
    "platform eng": "Platform",
    "platform team": "Platform",
    "ai memory": "AI Agents",
    "ai agents team": "AI Agents",
    "memory systems": "AI Agents",
    "secops": "Security",
    "security team": "Security",
    "infra": "Infrastructure",
    "atlas": "Project Atlas",
    "helios": "Project Helios",
    "beacon": "Project Beacon",
    "sentinel": "Project Sentinel",
}


def parse_utc_timestamp(value: datetime | str) -> datetime:
    if isinstance(value, datetime):
        dt = value
    else:
        raw = str(value).strip()
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        dt = datetime.fromisoformat(raw)
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def format_utc_timestamp(dt: datetime | str) -> str:
    return parse_utc_timestamp(dt).strftime("%Y-%m-%dT%H:%M:%SZ")


def canonicalize_entity(name: str) -> str:
    cleaned = re.sub(r"\s+", " ", str(name).strip()).rstrip(".,;:")
    return ENTITY_ALIASES.get(cleaned.lower(), cleaned)


class TemporalFact(BaseModel):
    id: str = ""
    subject: str
    predicate: str
    object: str
    cardinality: Literal["functional", "multi_valued"] | None = None
    valid_at: datetime
    invalid_at: datetime | None = None
    ingested_at: datetime
    expired_at: datetime | None = None
    superseded_by: str | None = None
    episode_id: str | None = None
    action: Literal["assert", "retract"] = "assert"
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)

    @field_validator("valid_at", "ingested_at", mode="before")
    @classmethod
    def _parse_req(cls, v: datetime | str) -> datetime:
        return parse_utc_timestamp(v)

    @field_validator("invalid_at", "expired_at", mode="before")
    @classmethod
    def _parse_opt(cls, v: datetime | str | None) -> datetime | None:
        return None if v is None else parse_utc_timestamp(v)

    @model_validator(mode="after")
    def _sync_cardinality(self) -> "TemporalFact":
        expected = PREDICATE_CARDINALITY[self.predicate]
        if self.cardinality is None:
            self.cardinality = expected
        elif self.cardinality != expected:
            raise ValueError(f"Mismatched cardinality for {self.predicate}")
        return self


_PREFIX_RE = re.compile(r"^(?:Correction|Audit backfill|HR backfill|CRM backfill|Update|Note)\s*:\s*", re.I)
_CLAUSE_PATTERNS: list[tuple[re.Pattern[str], str, Literal["assert", "retract"]]] = [
    (re.compile(r"^(.+?)\s+(?:(?:HQ|headquarters)\s+(?:is\s+in|moved\s+to|relocated\s+to)|(?:moved|relocated)\s+(?:HQ|headquarters)\s+to)\s+(.+)$", re.I), "hq_city", "assert"),
    (re.compile(r"^(.+?)\s+(?:started\s+on|is\s+on\s+the|upgraded\s+to|switched\s+to)\s+(.+?)\s+plan$", re.I), "subscription_plan", "assert"),
    (re.compile(r"^(.+?)\s+(?:works\s+in|is\s+based\s+in|moved\s+to|transferred\s+to|relocated\s+to)\s+(.+?)(?:\s+office)?$", re.I), "office_city", "assert"),
    (re.compile(r"^(.+?)\s+(?:joined|transferred\s+to|is\s+on)\s+(?:the\s+)?(.+?)\s+team$", re.I), "team", "assert"),
    (re.compile(r"^(.+?)\s+(?:serves\s+as|was\s+promoted\s+to|role\s+is)\s+(.+)$", re.I), "role", "assert"),
    (re.compile(r"^(.+?)\s+(?:now\s+)?reports\s+to\s+(.+)$", re.I), "reports_to", "assert"),
    (re.compile(r"^(.+?)\s+(?:has\s+skill|gained\s+skill|is\s+skilled\s+in|learned)\s+(.+)$", re.I), "has_skill", "assert"),
    (re.compile(r"^(.+?)\s+(?:left|rolled\s+off|no\s+longer\s+works\s+on)\s+(.+)$", re.I), "works_on", "retract"),
    (re.compile(r"^(.+?)\s+(?:works\s+on|joined|was\s+assigned\s+to)\s+(.+)$", re.I), "works_on", "assert"),
]


def extract_facts_from_episode(episode: dict[str, Any]) -> list[TemporalFact]:
    ep_id = str(episode["id"]).strip()
    protected = str(episode["text"]).replace("Inc.", "Inc<DOT>").replace("Corp.", "Corp<DOT>").replace("N.Y.C.", "N<DOT>Y<DOT>C<DOT>")
    parts = re.split(r"(?<=[.!?;])\s+|\s*;\s*", protected.strip())
    clauses = [_PREFIX_RE.sub("", p.replace("<DOT>", ".").strip().rstrip(".")).strip() for p in parts if p.strip()]
    facts: list[TemporalFact] = []
    for idx, clause in enumerate([c for c in clauses if c], start=1):
        for pattern, pred, action in _CLAUSE_PATTERNS:
            m = pattern.match(clause)
            if m:
                facts.append(
                    TemporalFact(
                        id=f"{ep_id}:f{idx}",
                        subject=canonicalize_entity(m.group(1)),
                        predicate=pred,
                        object=canonicalize_entity(m.group(2)),
                        valid_at=episode["valid_at"],
                        ingested_at=episode["ingested_at"],
                        episode_id=ep_id,
                        action=action,
                    )
                )
                break
        else:
            raise ValueError(f"Unrecognized clause in episode {ep_id}: {clause!r}")
    return facts


def open_isolated_db(db_path: Path | str | None = None) -> sqlite3.Connection:
    source = Path(db_path) if db_path is not None else (DATA_DIR / "memory.db")
    src_conn = sqlite3.connect(f"file:{source.resolve()}?mode=ro", uri=True)
    mem_conn = sqlite3.connect(":memory:")
    try:
        src_conn.backup(mem_conn)
    finally:
        src_conn.close()
    mem_conn.row_factory = sqlite3.Row
    mem_conn.execute("PRAGMA foreign_keys = ON;")
    return mem_conn


class BiTemporalStore:
    def __init__(self, db_or_conn: sqlite3.Connection | Path | str | None = None) -> None:
        if isinstance(db_or_conn, sqlite3.Connection):
            self.conn = db_or_conn
            self.conn.row_factory = sqlite3.Row
            self.conn.execute("PRAGMA foreign_keys = ON;")
        else:
            self.conn = open_isolated_db(db_or_conn)

    def has_episode(self, episode_id: str) -> bool:
        return self.conn.execute("SELECT 1 FROM episodes WHERE id = ?", (episode_id,)).fetchone() is not None

    def ensure_entity(self, canonical_name: str, first_seen_at: str) -> None:
        self.conn.execute(
            "INSERT OR IGNORE INTO entities (canonical_name, entity_type, aliases_json, first_seen_at) VALUES (?, 'entity', '[]', ?)",
            (canonical_name, first_seen_at),
        )

    def record_episode(self, episode: dict[str, Any], entities: list[str] | None = None) -> None:
        self.conn.execute(
            "INSERT OR IGNORE INTO episodes (id, source, text, valid_at, ingested_at, entities_json) VALUES (?, ?, ?, ?, ?, ?)",
            (
                str(episode["id"]), str(episode.get("source", "direct")), str(episode["text"]),
                format_utc_timestamp(episode["valid_at"]), format_utc_timestamp(episode["ingested_at"]),
                json.dumps(sorted(set(entities or []))),
            ),
        )
        self.conn.commit()

    def insert_edge(self, fact: TemporalFact) -> str:
        edge_id = fact.id or f"{fact.episode_id or 'manual'}:{fact.subject}:{fact.predicate}:{fact.object}"
        ep_id = fact.episode_id or "manual"
        ing_ts = format_utc_timestamp(fact.ingested_at)
        if not self.has_episode(ep_id):
            self.record_episode(
                {"id": ep_id, "source": "direct_insert", "text": f"{fact.subject} {fact.predicate} {fact.object}", "valid_at": format_utc_timestamp(fact.valid_at), "ingested_at": ing_ts},
                entities=[fact.subject, fact.object],
            )
        self.ensure_entity(fact.subject, ing_ts)
        self.ensure_entity(fact.object, ing_ts)
        self.conn.execute(
            "INSERT INTO edges (id, subject, predicate, object, cardinality, valid_at, invalid_at, ingested_at, expired_at, superseded_by, episode_id, confidence) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                edge_id, fact.subject, fact.predicate, fact.object, fact.cardinality,
                format_utc_timestamp(fact.valid_at), format_utc_timestamp(fact.invalid_at) if fact.invalid_at else None,
                ing_ts, format_utc_timestamp(fact.expired_at) if fact.expired_at else None,
                fact.superseded_by, ep_id, float(fact.confidence),
            ),
        )
        self.conn.commit()
        return edge_id

    def get_edges(self, subject: str | None = None, predicate: str | None = None, include_inactive: bool = True) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if subject is not None:
            clauses.append("subject = ?")
            params.append(subject)
        if predicate is not None:
            clauses.append("predicate = ?")
            params.append(predicate)
        if not include_inactive:
            clauses.append("invalid_at IS NULL AND expired_at IS NULL")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        return [dict(r) for r in self.conn.execute(f"SELECT * FROM edges {where} ORDER BY valid_at ASC, ingested_at ASC, id ASC", params).fetchall()]

    def get_supersession_log(self) -> list[dict[str, Any]]:
        return [dict(r) for r in self.conn.execute("SELECT * FROM supersession_log ORDER BY id ASC").fetchall()]


def _ingest_single_fact(store: BiTemporalStore, fact: TemporalFact) -> None:
    valid_ts = format_utc_timestamp(fact.valid_at)
    ing_ts = format_utc_timestamp(fact.ingested_at)
    non_expired = [r for r in store.get_edges(subject=fact.subject, predicate=fact.predicate, include_inactive=True) if r.get("expired_at") is None]
    if fact.cardinality == "multi_valued":
        if fact.action == "retract":
            for row in non_expired:
                if row["object"] == fact.object and parse_utc_timestamp(row["valid_at"]) <= fact.valid_at and (row["invalid_at"] is None or parse_utc_timestamp(row["invalid_at"]) > fact.valid_at):
                    store.conn.execute("UPDATE edges SET invalid_at = ? WHERE id = ?", (valid_ts, row["id"]))
                    store.conn.execute(
                        "INSERT INTO supersession_log (old_edge_id, new_edge_id, reason, previous_invalid_at, new_invalid_at, recorded_at) VALUES (?, ?, ?, ?, ?, ?)",
                        (row["id"], f"retract:{fact.episode_id or 'manual'}", "multi_valued_retraction", row["invalid_at"], valid_ts, ing_ts),
                    )
            store.conn.commit()
            return
        for row in non_expired:
            if row["object"] == fact.object and (row["invalid_at"] is None or parse_utc_timestamp(row["invalid_at"]) > fact.valid_at):
                return
        store.insert_edge(fact)
        return

    for row in non_expired:
        if parse_utc_timestamp(row["valid_at"]) == fact.valid_at:
            if row["object"] == fact.object:
                return
            new_id = store.insert_edge(fact)
            store.conn.execute("UPDATE edges SET invalid_at = ?, expired_at = ?, superseded_by = ? WHERE id = ?", (valid_ts, ing_ts, new_id, row["id"]))
            store.conn.execute(
                "INSERT INTO supersession_log (old_edge_id, new_edge_id, reason, previous_invalid_at, new_invalid_at, recorded_at) VALUES (?, ?, ?, ?, ?, ?)",
                (row["id"], new_id, "retroactive_correction", row["invalid_at"], valid_ts, ing_ts),
            )
            store.conn.commit()
            break
    else:
        new_id = store.insert_edge(fact)

    chain = [r for r in store.get_edges(subject=fact.subject, predicate=fact.predicate, include_inactive=True) if r.get("expired_at") is None]
    chain.sort(key=lambda r: (parse_utc_timestamp(r["valid_at"]), parse_utc_timestamp(r["ingested_at"]), r["id"]))
    for idx, curr in enumerate(chain):
        nxt = chain[idx + 1] if idx + 1 < len(chain) else None
        exp_inv, exp_sup = (nxt["valid_at"], nxt["id"]) if nxt else (None, None)
        if curr["invalid_at"] != exp_inv or curr["superseded_by"] != exp_sup:
            reason = "functional_supersession" if (curr["invalid_at"] is None and exp_sup == new_id) else "chronological_repair"
            store.conn.execute("UPDATE edges SET invalid_at = ?, superseded_by = ? WHERE id = ?", (exp_inv, exp_sup, curr["id"]))
            store.conn.execute(
                "INSERT INTO supersession_log (old_edge_id, new_edge_id, reason, previous_invalid_at, new_invalid_at, recorded_at) VALUES (?, ?, ?, ?, ?, ?)",
                (curr["id"], exp_sup or "", reason, curr["invalid_at"], exp_inv, ing_ts),
            )
    store.conn.commit()


def ingest_with_chronological_repair(store: BiTemporalStore, episode: dict[str, Any]) -> None:
    ep_id = str(episode["id"]).strip()
    if store.has_episode(ep_id):
        return
    facts = extract_facts_from_episode(episode)
    store.record_episode(episode, entities=sorted({f.subject for f in facts} | {f.object for f in facts}))
    for fact in facts:
        _ingest_single_fact(store, fact)


def query_memory_as_of(
    store: BiTemporalStore,
    entity: str | None = None,
    valid_time: datetime | str | None = None,
    system_time: datetime | str | None = None,
    predicate: str | None = None,
) -> list[dict[str, Any]]:
    st = parse_utc_timestamp(system_time) if system_time is not None else datetime(9999, 12, 31, 23, 59, 59, tzinfo=timezone.utc)
    vt = parse_utc_timestamp(valid_time) if valid_time is not None else st
    canon_entity = canonicalize_entity(entity) if entity is not None else None
    candidates = store.get_edges(subject=canon_entity, predicate=predicate, include_inactive=True)
    logs_by_edge: dict[str, list[dict[str, Any]]] = {}
    for entry in store.get_supersession_log():
        logs_by_edge.setdefault(entry["old_edge_id"], []).append(entry)

    active: list[dict[str, Any]] = []
    for edge in candidates:
        if parse_utc_timestamp(edge["ingested_at"]) > st:
            continue
        if edge["expired_at"] is not None and parse_utc_timestamp(edge["expired_at"]) <= st:
            continue
        edge_logs = sorted(logs_by_edge.get(edge["id"], []), key=lambda l: (parse_utc_timestamp(l["recorded_at"]), int(l["id"])))
        if not edge_logs:
            eff_invalid_str = edge["invalid_at"]
        else:
            past = [l for l in edge_logs if parse_utc_timestamp(l["recorded_at"]) <= st]
            eff_invalid_str = past[-1]["new_invalid_at"] if past else edge_logs[0]["previous_invalid_at"]
        if parse_utc_timestamp(edge["valid_at"]) > vt:
            continue
        if eff_invalid_str is not None and vt >= parse_utc_timestamp(eff_invalid_str):
            continue
        active.append({**edge, "effective_invalid_at": eff_invalid_str})
    return active


def traverse_graph_neighborhood(
    store: BiTemporalStore,
    seed_entity: str,
    valid_time: datetime | str | None = None,
    system_time: datetime | str | None = None,
    max_hops: int = 2,
    hop_decay: float = 0.6,
    recency_half_life_days: float = 180.0,
) -> dict[str, Any]:
    seed = canonicalize_entity(seed_entity)
    all_edges = store.get_edges(include_inactive=True)
    active_edges = query_memory_as_of(store, entity=None, valid_time=valid_time, system_time=system_time)
    superseded_excluded = max(0, len(all_edges) - len(active_edges))
    if valid_time is not None:
        ref_dt = parse_utc_timestamp(valid_time)
    elif system_time is not None:
        ref_dt = parse_utc_timestamp(system_time)
    elif active_edges:
        ref_dt = max(parse_utc_timestamp(e["valid_at"]) for e in active_edges)
    else:
        ref_dt = datetime(2025, 11, 1, tzinfo=timezone.utc)

    adj: dict[str, list[tuple[str, str, dict[str, Any]]]] = {}
    for edge in active_edges:
        adj.setdefault(edge["subject"], []).append((edge["object"], "outgoing", edge))
        adj.setdefault(edge["object"], []).append((edge["subject"], "incoming", edge))

    node_scores: dict[str, float] = {seed: 1.0}
    best_edge_by_id: dict[str, dict[str, Any]] = {}
    queue: deque[tuple[str, int]] = deque([(seed, 0)])
    visited_hop: dict[str, int] = {seed: 0}

    while queue:
        curr, hop = queue.popleft()
        if hop >= max_hops:
            continue
        next_hop = hop + 1
        hop_weight = hop_decay ** (next_hop - 1)
        for neighbor, direction, edge in adj.get(curr, []):
            age_days = max(0.0, (ref_dt - parse_utc_timestamp(edge["valid_at"])).total_seconds() / 86400.0)
            recency_weight = math.exp(-math.log(2.0) * age_days / max(1.0, recency_half_life_days))
            score = round(hop_weight * recency_weight * float(edge.get("confidence", 1.0)), 6)
            existing = best_edge_by_id.get(edge["id"])
            if existing is None or score > existing["score"]:
                best_edge_by_id[edge["id"]] = {**edge, "hop": next_hop, "direction": direction, "score": score}
            if score > node_scores.get(neighbor, 0.0):
                node_scores[neighbor] = score
            if neighbor not in visited_hop or next_hop < visited_hop[neighbor]:
                visited_hop[neighbor] = next_hop
                queue.append((neighbor, next_hop))

    return {
        "seed": seed,
        "nodes": node_scores,
        "edges": sorted(best_edge_by_id.values(), key=lambda x: (-x["score"], x["hop"], x["id"])),
        "superseded_excluded": superseded_excluded,
    }


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class HybridTemporalRetriever:
    def __init__(self, store: BiTemporalStore) -> None:
        self.store = store
        self.last_audit: dict[str, Any] = {}

    def _detect_query_entities(self, query: str, active_edges: list[dict[str, Any]]) -> list[str]:
        q_lower = query.lower()
        known_subjects = {e["subject"] for e in active_edges}
        known_objects = {e["object"] for e in active_edges}
        matched: list[str] = []
        for subj in sorted(known_subjects):
            if subj.lower() in q_lower:
                matched.append(subj)
        for alias, canon in ENTITY_ALIASES.items():
            if re.search(rf"\b{re.escape(alias)}\b", q_lower) and canon in known_subjects and canon not in matched:
                matched.append(canon)
        if not matched:
            for obj in sorted(known_objects):
                if obj.lower() in q_lower and obj not in matched:
                    matched.append(obj)
        return matched

    @staticmethod
    def _bm25_scores(query_tokens: list[str], doc_tokens_list: list[list[str]], k1: float = 1.5, b: float = 0.75) -> list[float]:
        n_docs = len(doc_tokens_list)
        if n_docs == 0 or not query_tokens:
            return [0.0] * n_docs
        avgdl = sum(len(d) for d in doc_tokens_list) / n_docs
        df: Counter[str] = Counter()
        tfs = [Counter(tokens) for tokens in doc_tokens_list]
        for c in tfs:
            for term in c:
                df[term] += 1
        q_unique = set(query_tokens)
        scores: list[float] = []
        for idx, tokens in enumerate(doc_tokens_list):
            dl = len(tokens)
            tf = tfs[idx]
            s = 0.0
            for term in q_unique:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                idf = math.log((n_docs - df[term] + 0.5) / (df[term] + 0.5) + 1.0)
                s += idf * (freq * (k1 + 1.0)) / (freq + k1 * (1.0 - b + b * dl / max(1.0, avgdl)))
            scores.append(s)
        return scores

    def retrieve(
        self,
        query: str,
        valid_time: datetime | str | None = None,
        system_time: datetime | str | None = None,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        all_edges = self.store.get_edges(include_inactive=True)
        active_edges = query_memory_as_of(self.store, entity=None, valid_time=valid_time, system_time=system_time)
        active_ids = {e["id"] for e in active_edges}
        rejected_ids = [e["id"] for e in all_edges if e["id"] not in active_ids]
        self.last_audit = {"active_edge_count": len(active_edges), "rejected_superseded_count": len(rejected_ids)}
        if not active_edges or top_k <= 0:
            return []

        seeds = self._detect_query_entities(query, active_edges)
        graph_edge_scores: dict[str, float] = {}
        for seed in seeds:
            sub = traverse_graph_neighborhood(self.store, seed_entity=seed, valid_time=valid_time, system_time=system_time, max_hops=2)
            for edge in sub["edges"]:
                graph_edge_scores[edge["id"]] = max(graph_edge_scores.get(edge["id"], 0.0), edge["score"])

        query_tokens = tokenize(query)
        doc_tokens = [
            tokenize(f"{e['subject']} {e['predicate'].replace('_', ' ')} {PREDICATE_SYNONYMS.get(e['predicate'], '')} {e['object']}")
            for e in active_edges
        ]
        bm25_raw = self._bm25_scores(query_tokens, doc_tokens)
        results: list[dict[str, Any]] = []
        for idx, edge in enumerate(active_edges):
            bm25 = bm25_raw[idx]
            g_score = graph_edge_scores.get(edge["id"], 0.0)
            subject_bonus = 1.0 if edge["subject"] in seeds else 0.0
            hybrid = round(bm25 + 0.75 * g_score + 0.5 * subject_bonus, 6) if bm25 > 0.0 else round(0.1 * g_score, 6)
            results.append(
                {
                    "edge_id": edge["id"],
                    "subject": edge["subject"],
                    "predicate": edge["predicate"],
                    "object": edge["object"],
                    "valid_at": edge["valid_at"],
                    "invalid_at": edge["effective_invalid_at"],
                    "ingested_at": edge["ingested_at"],
                    "episode_id": edge["episode_id"],
                    "bm25_score": round(bm25, 6),
                    "graph_score": round(g_score, 6),
                    "score": hybrid,
                    "fact_text": f"{edge['subject']} {edge['predicate']} {edge['object']}",
                    "status": "active",
                }
            )
        results.sort(key=lambda r: (-r["score"], -r["bm25_score"], r["edge_id"]))
        return results[:top_k]


def evaluate_bitemporal_memory(data_dir: Path | str | None = None) -> dict[str, Any]:
    """Run the end-to-end bi-temporal memory evaluation & audit benchmark on eval_timeline.json."""
    target_dir = Path(data_dir) if data_dir is not None else DATA_DIR
    store = BiTemporalStore(target_dir / "memory.db")
    episodes = json.loads((target_dir / "memory_episodes.json").read_text(encoding="utf-8"))
    eval_cases = json.loads((target_dir / "eval_timeline.json").read_text(encoding="utf-8"))

    for ep in episodes:
        ingest_with_chronological_repair(store, ep)

    retriever = HybridTemporalRetriever(store)
    category_stats: dict[str, list[bool]] = {
        "current": [],
        "valid_at_historical": [],
        "system_belief_audit": [],
        "contradiction_trap": [],
    }
    stale_leaks = 0
    per_query: list[dict[str, Any]] = []

    for case in eval_cases:
        cat = case["category"]
        expected = set(case["expected_objects"])
        forbidden = set(case["forbidden_objects"])

        if cat == "contradiction_trap":
            hits = retriever.retrieve(
                case["query"],
                valid_time=case["valid_time"],
                system_time=case["system_time"],
                top_k=5,
            )
            matched_objs = {
                h["object"]
                for h in hits
                if h["subject"] == case["entity"] and h["predicate"] == case["predicate"]
            }
            leaked_objs = {h["object"] for h in hits} & forbidden
            top1_ok = bool(hits) and (len(expected) > 1 or hits[0]["object"] in expected)
            passed = expected.issubset(matched_objs) and top1_ok and not leaked_objs
        else:
            hits = query_memory_as_of(
                store,
                entity=case["entity"],
                valid_time=case["valid_time"],
                system_time=case["system_time"],
                predicate=case["predicate"],
            )
            matched_objs = {h["object"] for h in hits}
            leaked_objs = matched_objs & forbidden
            passed = matched_objs == expected and not leaked_objs

        if leaked_objs:
            stale_leaks += 1
        category_stats.setdefault(cat, []).append(passed)
        per_query.append(
            {
                "id": case["id"],
                "category": cat,
                "passed": passed,
                "expected": sorted(expected),
                "matched": sorted(matched_objs),
                "leaked": sorted(leaked_objs),
            }
        )

    all_edges = store.get_edges(include_inactive=True)
    edge_ids = {e["id"] for e in all_edges}
    active_edges = store.get_edges(include_inactive=False)
    logs = store.get_supersession_log()

    superseded_refs_valid = all(
        (e["superseded_by"] is None or e["superseded_by"] in edge_ids)
        for e in all_edges
    )
    log_refs_valid = all(
        (entry["old_edge_id"] in edge_ids and bool(entry["recorded_at"]))
        for entry in logs
    )
    non_destructive = len(all_edges) >= 45 and len(logs) >= 12
    audit_verified = bool(superseded_refs_valid and log_refs_valid and non_destructive)

    def _acc(vals: list[bool]) -> float:
        return round(sum(1 for v in vals if v) / len(vals), 4) if vals else 0.0

    total = len(eval_cases)
    passed_count = sum(1 for item in per_query if item["passed"])
    return {
        "total_queries": total,
        "passed_queries": passed_count,
        "current_accuracy": _acc(category_stats["current"]),
        "historical_accuracy": _acc(category_stats["valid_at_historical"]),
        "system_belief_accuracy": _acc(category_stats["system_belief_audit"]),
        "contradiction_trap_accuracy": _acc(category_stats["contradiction_trap"]),
        "overall_accuracy": round(passed_count / total, 4) if total else 0.0,
        "stale_leakage_rate": round(stale_leaks / total, 4) if total else 0.0,
        "audit_verified": audit_verified,
        "supersession_count": len(logs),
        "total_edges": len(all_edges),
        "active_edges": len(active_edges),
        "per_query": per_query,
    }


if __name__ == "__main__":
    report = evaluate_bitemporal_memory()
    assert report["overall_accuracy"] == 1.0, report
    assert report["current_accuracy"] == 1.0, report
    assert report["historical_accuracy"] == 1.0, report
    assert report["system_belief_accuracy"] == 1.0, report
    assert report["contradiction_trap_accuracy"] == 1.0, report
    assert report["stale_leakage_rate"] == 0.0, report
    assert report["audit_verified"] is True, report
    print("Bi-temporal evaluation suite passed:", {k: v for k, v in report.items() if k != "per_query"})

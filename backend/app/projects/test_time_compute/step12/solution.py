from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import re
from typing import Any
import torch
import torch.nn as nn

torch.manual_seed(42)
torch.set_num_threads(1)

VALID_OPS = ("+", "-", "*", "//")
STEP_PATTERN = re.compile(r"^\s*(-?\d+)\s*(\+|-|\*|//)\s*(-?\d+)\s*=\s*(-?\d+)\s*$")


def resolve_data_dir() -> Path:
    candidates = [
        Path("app/project_data/test_time_compute"),
        Path("tutorials/test_time_compute/data"),
        Path("data"),
    ]
    if "__file__" in globals():
        here = Path(__file__).resolve()
        candidates.append(here.parent.parent / "data")
        candidates.append(here.parent.parent.parent.parent / "project_data" / "test_time_compute")
    candidates.append(Path("/app/app/project_data/test_time_compute"))
    for candidate in candidates:
        if (candidate / "problems.json").exists():
            return candidate
    return Path("/app/app/project_data/test_time_compute")


DATA_DIR = resolve_data_dir()


def load_problems(filename: str = "problems.json") -> list[dict[str, Any]]:
    return json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))["problems"]


@dataclass(frozen=True)
class ReasoningState:
    numbers: tuple[int, ...]
    target: int
    history: tuple[str, ...] = ()
    depth: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "numbers", tuple(int(x) for x in self.numbers))
        object.__setattr__(self, "target", int(self.target))
        object.__setattr__(self, "history", tuple(str(h) for h in self.history))
        object.__setattr__(self, "depth", int(self.depth))


def apply_operation(state: ReasoningState, idx_a: int, idx_b: int, op: str) -> ReasoningState:
    n = len(state.numbers)
    if idx_a == idx_b or not (0 <= idx_a < n) or not (0 <= idx_b < n):
        raise ValueError("Invalid operand indices.")
    if op not in VALID_OPS:
        raise ValueError(f"Unsupported operator {op!r}.")
    a, b = state.numbers[idx_a], state.numbers[idx_b]
    if op == "+":
        result = a + b
    elif op == "-":
        if a - b <= 0:
            raise ValueError("Subtraction must produce positive integer.")
        result = a - b
    elif op == "*":
        result = a * b
    else:
        if b <= 0 or a % b != 0:
            raise ValueError("Exact integer division required.")
        result = a // b
    remaining = [val for k, val in enumerate(state.numbers) if k not in (idx_a, idx_b)]
    return ReasoningState(
        numbers=tuple(sorted(remaining + [result])),
        target=state.target,
        history=state.history + (f"{a} {op} {b} = {result}",),
        depth=state.depth + 1,
    )


def verify_solution_trace(
    initial_pool: list[int] | tuple[int, ...],
    target: int,
    trace: list[str] | tuple[str, ...],
) -> dict[str, Any]:
    state = ReasoningState(numbers=tuple(sorted(int(x) for x in initial_pool)), target=int(target))
    for step_str in trace:
        match = STEP_PATTERN.match(str(step_str))
        if not match:
            return {"is_correct": False}
        a, op, b, claimed = int(match.group(1)), match.group(2), int(match.group(3)), int(match.group(4))
        try:
            idx_a = state.numbers.index(a)
        except ValueError:
            return {"is_correct": False}
        idx_b = next((pos for pos, val in enumerate(state.numbers) if pos != idx_a and val == b), None)
        if idx_b is None:
            return {"is_correct": False}
        try:
            nxt = apply_operation(state, idx_a, idx_b, op)
        except ValueError:
            return {"is_correct": False}
        if int(nxt.history[-1].split("=")[-1].strip()) != claimed:
            return {"is_correct": False}
        state = nxt
    return {"is_correct": state.target in state.numbers}


def enumerate_unique_transitions(state: ReasoningState) -> list[tuple[str, int, int, int, ReasoningState]]:
    seen: set[tuple[int, ...]] = set()
    transitions: list[tuple[str, int, int, int, ReasoningState]] = []
    n = len(state.numbers)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            for op in VALID_OPS:
                if op in ("+", "*") and i > j:
                    continue
                try:
                    nxt = apply_operation(state, i, j, op)
                except ValueError:
                    continue
                if nxt.numbers not in seen:
                    seen.add(nxt.numbers)
                    res = int(nxt.history[-1].split("=")[-1].strip())
                    transitions.append((op, state.numbers[i], state.numbers[j], res, nxt))
    return transitions


def extract_step_features(
    prev_state: ReasoningState,
    next_state: ReasoningState,
    op: str,
    a: int,
    b: int,
    result: int,
    max_depth: int,
    operator_valid: bool = True,
) -> list[float]:
    target = prev_state.target
    prev_dist = min(abs(x - target) for x in prev_state.numbers) if prev_state.numbers else abs(target)
    next_dist = min(abs(x - target) for x in next_state.numbers) if next_state.numbers else abs(target)
    scale = max(1.0, float(abs(target)))
    norm_min_dist = min(2.0, float(next_dist) / scale)
    step_delta = max(-1.0, min(1.0, float(prev_dist - next_dist) / max(1.0, float(prev_dist) + 1.0)))
    op_val = 1.0 if operator_valid else 0.0
    depth_ratio = min(1.0, float(next_state.depth) / max(1, max_depth))
    is_identity_op = (op == "*" and (a == 1 or b == 1)) or (op == "//" and b == 1)
    if is_identity_op or next_state.numbers == prev_state.numbers:
        redundancy = 1.0
    elif result == a or result == b or (result in prev_state.numbers and next_state.numbers.count(result) > 1):
        redundancy = 0.5
    else:
        redundancy = 0.0
    exact_hit = 1.0 if target in next_state.numbers else 0.0
    remaining_ratio = max(0.0, float(len(next_state.numbers) - 1) / max(1, max_depth))
    if exact_hit == 1.0:
        reachability = 1.0
    elif len(next_state.numbers) <= 1 or not operator_valid:
        reachability = 0.0
    elif len(next_state.numbers) == 2:
        x, y = next_state.numbers
        one_step = {x + y, x * y}
        if x > y:
            one_step.add(x - y)
        if y > x:
            one_step.add(y - x)
        if y > 0 and x % y == 0:
            one_step.add(x // y)
        if x > 0 and y % x == 0:
            one_step.add(y // x)
        reachability = 0.95 if target in one_step else 0.0
    else:
        max_val = 1
        for v in next_state.numbers:
            max_val = (max_val + v) if v <= 1 else min(1_000_000, max_val * v)
        upper = max(max_val, sum(next_state.numbers))
        if target > upper:
            reachability = 0.0
        else:
            best_pair_dist = next_dist
            nums = next_state.numbers
            for ii in range(len(nums)):
                for jj in range(ii + 1, len(nums)):
                    u, w = nums[ii], nums[jj]
                    cands = [u + w, u * w]
                    if u != w:
                        cands.append(abs(u - w))
                    if w > 0 and u % w == 0:
                        cands.append(u // w)
                    if u > 0 and w % u == 0:
                        cands.append(w // u)
                    for cv in cands:
                        best_pair_dist = min(best_pair_dist, abs(cv - target))
            reachability = 0.5 + 0.5 / (1.0 + float(best_pair_dist) / scale)
    return [
        round(norm_min_dist, 6),
        round(step_delta, 6),
        round(op_val, 6),
        round(depth_ratio, 6),
        round(redundancy, 6),
        round(exact_hit, 6),
        round(remaining_ratio, 6),
        round(reachability, 6),
    ]


class ProcessRewardModel(nn.Module):
    def __init__(self, input_dim: int = 8, hidden_dim: int = 32) -> None:
        super().__init__()
        mid_dim = max(4, hidden_dim // 2)
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, mid_dim),
            nn.ReLU(),
            nn.Linear(mid_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inp = x.unsqueeze(0) if x.dim() == 1 else x
        return self.net(inp)

    def predict_step_probs(self, x: torch.Tensor) -> torch.Tensor:
        was_training = self.training
        self.eval()
        try:
            with torch.no_grad():
                probs = torch.sigmoid(self.forward(x)).squeeze(-1)
        finally:
            if was_training:
                self.train()
        return probs


def train_reference_prm(seed: int = 42) -> ProcessRewardModel:
    torch.manual_seed(seed)
    payload = json.loads((DATA_DIR / "prm_traces.json").read_text(encoding="utf-8"))
    train_rows = [r for r in payload["step_prefixes"] if r["split"] == "train"]
    X_tr = torch.tensor([r["features"] for r in train_rows], dtype=torch.float32)
    y_tr = torch.tensor([[float(r["step_valid"])] for r in train_rows], dtype=torch.float32)
    model = ProcessRewardModel(input_dim=X_tr.shape[1], hidden_dim=32)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=1e-4)
    crit = nn.BCEWithLogitsLoss()
    for _ in range(100):
        model.train()
        opt.zero_grad(set_to_none=True)
        loss = crit(model(X_tr), y_tr)
        loss.backward()
        opt.step()
    model.eval()
    return model


def generate_rollout_pool(problem: dict[str, Any], max_samples: int = 16, seed: int = 42) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    max_depth = int(problem.get("max_depth", max(1, len(problem["pool"]) - 1)))
    target = int(problem["target"])
    scale = max(1.0, float(abs(target)))
    pool_out: list[dict[str, Any]] = []
    for _ in range(max_samples):
        curr = ReasoningState(numbers=tuple(sorted(problem["pool"])), target=target)
        feats: list[list[float]] = []
        for _ in range(max_depth):
            if target in curr.numbers or len(curr.numbers) < 2:
                break
            transitions = enumerate_unique_transitions(curr)
            if not transitions:
                break
            logits = [
                ((8.0 if target in nxt.numbers else 0.0) - 4.0 * (min(abs(x - target) for x in nxt.numbers) / scale)) / 0.55
                for _, _, _, _, nxt in transitions
            ]
            m_max = max(logits)
            weights = [math.exp(lg - m_max) for lg in logits]
            draw = rng.random() * sum(weights)
            cum = 0.0
            pick = transitions[-1]
            for tr, w in zip(transitions, weights):
                cum += w
                if draw <= cum:
                    pick = tr
                    break
            op, a, b, res, nxt = pick
            feats.append(extract_step_features(curr, nxt, op, a, b, res, max_depth, True))
            curr = nxt
        ans = target if target in curr.numbers else min(curr.numbers, key=lambda x: abs(x - target))
        pool_out.append({"trace": list(curr.history), "final_answer": int(ans), "step_features": feats})
    return pool_out


def solve_greedy_cot(problem: dict[str, Any]) -> bool:
    pool = problem["pool"]
    target = int(problem["target"])
    max_depth = int(problem.get("max_depth", max(1, len(pool) - 1)))
    curr = ReasoningState(numbers=tuple(sorted(int(x) for x in pool)), target=target)
    for _ in range(max_depth):
        if target in curr.numbers:
            break
        transitions = enumerate_unique_transitions(curr)
        if not transitions:
            break
        curr = min(transitions, key=lambda t: (min(abs(x - target) for x in t[4].numbers), len(t[4].numbers), t[4].numbers))[4]
    return bool(verify_solution_trace(pool, target, curr.history)["is_correct"])


def solve_majority_from_pool(problem: dict[str, Any], rollouts: list[dict[str, Any]]) -> bool:
    counts = Counter(int(r["final_answer"]) for r in rollouts)
    win_ans = counts.most_common(1)[0][0]
    win_trace = next(r["trace"] for r in rollouts if int(r["final_answer"]) == win_ans)
    return bool(verify_solution_trace(problem["pool"], problem["target"], win_trace)["is_correct"])


def solve_prm_bon_from_pool(
    problem: dict[str, Any], rollouts: list[dict[str, Any]], prm_model: ProcessRewardModel
) -> bool:
    best_r = max(
        rollouts,
        key=lambda r: float(prm_model.predict_step_probs(torch.tensor(r["step_features"], dtype=torch.float32)).min().item())
        if r["step_features"]
        else 0.0,
    )
    return bool(verify_solution_trace(problem["pool"], problem["target"], best_r["trace"])["is_correct"])


def solve_beam_search(problem: dict[str, Any], prm_model: ProcessRewardModel, beam_width: int, branch_factor: int = 6) -> bool:
    pool = problem["pool"]
    target = int(problem["target"])
    depth_limit = int(problem.get("max_depth", max(1, len(pool) - 1)))
    root = ReasoningState(numbers=tuple(sorted(int(x) for x in pool)), target=target)
    if target in root.numbers:
        return True
    beam: list[tuple[float, ReasoningState]] = [(1.0, root)]
    visited: set[tuple[int, ...]] = {root.numbers}
    for _ in range(depth_limit):
        cands: list[tuple[float, ReasoningState]] = []
        for path_score, state in beam:
            transitions = enumerate_unique_transitions(state)
            if not transitions:
                continue
            feats = [extract_step_features(state, nxt, op, a, b, res, depth_limit, True) for op, a, b, res, nxt in transitions]
            probs = prm_model.predict_step_probs(torch.tensor(feats, dtype=torch.float32)).tolist()
            local = sorted(
                ((min(path_score, float(p)), -min(abs(x - target) for x in nxt.numbers), nxt) for (_, _, _, _, nxt), p in zip(transitions, probs)),
                key=lambda item: (item[0], item[1]),
                reverse=True,
            )
            for sc, _, nxt in local[:branch_factor]:
                if target in nxt.numbers:
                    return bool(verify_solution_trace(pool, target, nxt.history)["is_correct"])
                if nxt.numbers not in visited:
                    visited.add(nxt.numbers)
                    cands.append((sc, nxt))
        if not cands:
            break
        cands.sort(key=lambda item: (item[0], -min(abs(x - target) for x in item[1].numbers)), reverse=True)
        beam = cands[:beam_width]
    return False


class MCTSNode:
    def __init__(self, state: ReasoningState, parent: "MCTSNode | None" = None, prior: float = 1.0, step_prob: float = 1.0) -> None:
        self.state = state
        self.parent = parent
        self.children: list[MCTSNode] = []
        self.untried_moves: list[tuple[float, ReasoningState]] | None = None
        self.visits = 0
        self.total_value = 0.0
        self.prior = float(prior)
        self.step_prob = float(step_prob)


def solve_mcts(problem: dict[str, Any], prm_model: ProcessRewardModel, node_budget: int, seed: int = 42) -> bool:
    rng = random.Random(seed)
    pool = problem["pool"]
    target = int(problem["target"])
    depth_limit = int(problem.get("max_depth", max(1, len(pool) - 1)))
    root = MCTSNode(ReasoningState(numbers=tuple(sorted(int(x) for x in pool)), target=target))
    if target in root.state.numbers:
        return True
    nodes_used = 0

    def _init(nd: MCTSNode) -> None:
        if nd.untried_moves is not None:
            return
        if nd.state.depth >= depth_limit or len(nd.state.numbers) < 2:
            nd.untried_moves = []
            return
        tr = enumerate_unique_transitions(nd.state)
        if not tr:
            nd.untried_moves = []
            return
        feats = [extract_step_features(nd.state, nxt, op, a, b, res, depth_limit, True) for op, a, b, res, nxt in tr]
        probs = prm_model.predict_step_probs(torch.tensor(feats, dtype=torch.float32)).tolist()
        paired = [(float(p), nxt) for (_, _, _, _, nxt), p in zip(tr, probs)]
        paired.sort(key=lambda item: (item[0], -min(abs(x - target) for x in item[1].numbers)))
        nd.untried_moves = paired

    while nodes_used < node_budget:
        nd = root
        while True:
            _init(nd)
            if nd.untried_moves or not nd.children:
                break
            pv = max(1, nd.visits)
            nd = max(
                nd.children,
                key=lambda c: float("inf") if c.visits == 0 else (c.total_value / c.visits) + 1.1 * c.prior * math.sqrt(math.log(pv) / c.visits),
            )
        _init(nd)
        if nd.untried_moves and nodes_used < node_budget:
            p_step, nxt = nd.untried_moves.pop()
            child = MCTSNode(nxt, parent=nd, prior=max(0.05, p_step), step_prob=p_step)
            nd.children.append(child)
            nodes_used += 1
            if target in child.state.numbers:
                return bool(verify_solution_trace(pool, target, child.state.history)["is_correct"])
            nd = child
        elif not nd.children:
            curr_b = nd
            while curr_b is not None:
                curr_b.visits += 1
                curr_b = curr_b.parent
            continue

        curr = nd.state
        min_p = nd.step_prob
        while curr.depth < depth_limit and len(curr.numbers) >= 2 and nodes_used < node_budget:
            tr = enumerate_unique_transitions(curr)
            if not tr:
                break
            feats = [extract_step_features(curr, nxt, op, a, b, res, depth_limit, True) for op, a, b, res, nxt in tr]
            probs = prm_model.predict_step_probs(torch.tensor(feats, dtype=torch.float32)).tolist()
            b_idx = max(range(len(tr)), key=lambda i: (1.0 if target in tr[i][4].numbers else 0.0, probs[i]))
            if target not in tr[b_idx][4].numbers and len(tr) > 1 and rng.random() < 0.25:
                top2 = sorted(range(len(tr)), key=lambda i: probs[i], reverse=True)[:2]
                b_idx = rng.choice(top2)
            curr = tr[b_idx][4]
            nodes_used += 1
            min_p = min(min_p, float(probs[b_idx]))
            if target in curr.numbers:
                return bool(verify_solution_trace(pool, target, curr.history)["is_correct"])
        dist = min(abs(x - target) for x in curr.numbers)
        reward = 0.7 * min_p + 0.3 / (1.0 + float(dist) / max(1.0, float(abs(target))))
        curr_b = nd
        while curr_b is not None:
            curr_b.visits += 1
            curr_b.total_value += reward
            curr_b = curr_b.parent
    return False


def benchmark_compute_scaling(
    problems: list[dict[str, Any]] | None = None,
    prm_model: ProcessRewardModel | None = None,
    budgets: tuple[int, ...] = (1, 4, 8, 16),
    seed: int = 42,
    precomputed_traces: dict[str, list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Benchmark Pass@1 scaling across budgets N=(1,4,8,16) for Greedy CoT, Majority Vote, PRM BoN, Beam, and MCTS."""
    prob_list = list(problems) if problems is not None else load_problems()
    if not prob_list:
        raise ValueError("problems must be non-empty.")

    model = prm_model if prm_model is not None else train_reference_prm(seed=seed)
    budget_list = [int(b) for b in budgets]
    max_n = max(budget_list)
    n_probs = float(len(prob_list))

    greedy_pass = round(sum(1 for p in prob_list if solve_greedy_cot(p)) / n_probs, 4)

    rollout_pools: dict[str, list[dict[str, Any]]] = {}
    for idx, p in enumerate(prob_list):
        pid = p.get("problem_id", f"p-{idx}")
        if precomputed_traces is not None and pid in precomputed_traces:
            rollout_pools[pid] = list(precomputed_traces[pid][:max_n])
        else:
            rollout_pools[pid] = generate_rollout_pool(p, max_samples=max_n, seed=seed + idx * 31)

    mv_curve: dict[int, float] = {}
    prm_curve: dict[int, float] = {}
    beam_curve: dict[int, float] = {}
    mcts_curve: dict[int, float] = {}

    for n_budget in budget_list:
        beam_w = min(6, max(1, n_budget // 2))
        mcts_b = 4 * n_budget

        mv_ok = 0
        prm_ok = 0
        beam_ok = 0
        mcts_ok = 0
        for idx, p in enumerate(prob_list):
            pid = p.get("problem_id", f"p-{idx}")
            sub_rollouts = rollout_pools[pid][:n_budget]
            if solve_majority_from_pool(p, sub_rollouts):
                mv_ok += 1
            if solve_prm_bon_from_pool(p, sub_rollouts, model):
                prm_ok += 1
            if solve_beam_search(p, model, beam_width=beam_w):
                beam_ok += 1
            if solve_mcts(p, model, node_budget=mcts_b, seed=seed + idx):
                mcts_ok += 1

        mv_curve[n_budget] = round(mv_ok / n_probs, 4)
        prm_curve[n_budget] = round(prm_ok / n_probs, 4)
        beam_curve[n_budget] = round(beam_ok / n_probs, 4)
        mcts_curve[n_budget] = round(mcts_ok / n_probs, 4)

    curves = {
        "majority_vote": mv_curve,
        "prm_best_of_n": prm_curve,
        "beam_search": beam_curve,
        "mcts": mcts_curve,
    }
    last_n = budget_list[-1]
    best_method = max(curves.keys(), key=lambda k: curves[k][last_n])

    return {
        "budgets": budget_list,
        "num_problems": len(prob_list),
        "greedy_cot_pass_at_1": greedy_pass,
        "scaling_curves": curves,
        "summary": {
            "best_method": best_method,
            "mcts_final_pass_at_1": mcts_curve[last_n],
            "prm_bon_final_pass_at_1": prm_curve[last_n],
            "majority_final_pass_at_1": mv_curve[last_n],
            "mcts_gain_over_greedy": round(mcts_curve[last_n] - greedy_pass, 4),
            "prm_gain_over_majority": round(prm_curve[last_n] - mv_curve[last_n], 4),
        },
    }


if __name__ == "__main__":
    report = benchmark_compute_scaling()
    curves = report["scaling_curves"]
    assert curves["mcts"][16] > curves["mcts"][1]
    assert curves["prm_best_of_n"][16] > curves["prm_best_of_n"][1]
    assert curves["mcts"][16] > report["greedy_cot_pass_at_1"]
    assert curves["mcts"][16] > curves["majority_vote"][16]
    assert curves["prm_best_of_n"][16] > curves["majority_vote"][16]
    print("Greedy CoT Pass@1:", report["greedy_cot_pass_at_1"])
    for method, curve in curves.items():
        print(f"  {method:15s}: {curve}")
    print("Summary:", report["summary"])

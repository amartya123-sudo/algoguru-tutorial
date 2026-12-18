from dataclasses import dataclass
import math
from typing import Any


@dataclass(frozen=True)
class ReasoningState:
    numbers: tuple[int, ...]
    target: int
    history: tuple[str, ...] = ()
    depth: int = 0


class MCTSNode:
    """Tree node storing MCTS visit counts, cumulative value, PRM prior, and links."""

    def __init__(
        self,
        state: ReasoningState,
        parent: "MCTSNode | None" = None,
        prior: float = 1.0,
        step_prob: float = 1.0,
    ) -> None:
        self.state = state
        self.parent = parent
        self.children: list[MCTSNode] = []
        self.untried_moves: list[Any] | None = None
        self.visits: int = 0
        self.total_value: float = 0.0
        self.prior: float = float(prior)
        self.step_prob: float = float(step_prob)

    @property
    def q_value(self) -> float:
        """Mean empirical value total_value / visits (0.0 when unvisited)."""
        return self.total_value / float(self.visits) if self.visits > 0 else 0.0


def ucb1_score(node: MCTSNode, exploration_weight: float = 1.414) -> float:
    """Compute UCB1 selection score: Q(node) + c * prior * sqrt(ln(N_parent) / N_node)."""
    if node.visits == 0:
        return float("inf")
    parent_visits = max(1, node.parent.visits if node.parent is not None else node.visits)
    exploitation = node.total_value / float(node.visits)
    exploration = float(exploration_weight) * node.prior * math.sqrt(
        math.log(float(parent_visits)) / float(node.visits)
    )
    return exploitation + exploration


def select_ucb1_child(node: MCTSNode, exploration_weight: float = 1.414) -> MCTSNode:
    """Select the child of node maximizing ucb1_score(child, exploration_weight)."""
    if not node.children:
        raise ValueError("Cannot select UCB1 child from a node with no children.")
    return max(node.children, key=lambda child: ucb1_score(child, exploration_weight=exploration_weight))


def backpropagate(node: MCTSNode | None, reward: float) -> None:
    """Propagate scalar reward from node up through all ancestors to the root."""
    curr = node
    while curr is not None:
        curr.visits += 1
        curr.total_value += float(reward)
        curr = curr.parent


if __name__ == "__main__":
    root = MCTSNode(ReasoningState((2, 3, 7, 10), 41))
    c1 = MCTSNode(ReasoningState((2, 7, 30), 41), parent=root, prior=0.8)
    c2 = MCTSNode(ReasoningState((3, 7, 20), 41), parent=root, prior=0.9)
    root.children.extend([c1, c2])
    first = select_ucb1_child(root)
    assert first is c1
    backpropagate(first, 0.4)
    second = select_ucb1_child(root)
    assert second is c2
    backpropagate(second, 0.9)
    assert root.visits == 2 and abs(c2.q_value - 0.9) < 1e-6
    print("Root visits:", root.visits, "c1 Q:", c1.q_value, "c2 Q:", c2.q_value)

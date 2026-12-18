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
        # TODO: Store state, parent, empty children list, untried_moves=None,
        # visits=0, total_value=0.0, prior=float(prior), and step_prob=float(step_prob).
        raise NotImplementedError("Implement MCTSNode.__init__")

    @property
    def q_value(self) -> float:
        """Mean empirical value total_value / visits (0.0 when unvisited)."""
        # TODO: Compute safe mean Q-value.
        raise NotImplementedError("Implement MCTSNode.q_value")


def ucb1_score(node: MCTSNode, exploration_weight: float = 1.414) -> float:
    """Compute UCB1 selection score: Q(node) + c * prior * sqrt(ln(N_parent) / N_node).

    Unvisited nodes (node.visits == 0) must return float('inf') so every child is tried at least once.
    """
    # TODO: Return float('inf') if node.visits == 0, else Q + c * prior * sqrt(ln(parent_visits) / visits).
    raise NotImplementedError("Implement ucb1_score")


def select_ucb1_child(node: MCTSNode, exploration_weight: float = 1.414) -> MCTSNode:
    """Select the child of node maximizing ucb1_score(child, exploration_weight)."""
    # TODO: Raise ValueError if node.children is empty; otherwise return max by ucb1_score.
    raise NotImplementedError("Implement select_ucb1_child")


def backpropagate(node: MCTSNode | None, reward: float) -> None:
    """Propagate scalar reward from node up through all ancestors to the root."""
    # TODO: Walk up curr = curr.parent until None, incrementing visits by 1 and total_value by reward.
    raise NotImplementedError("Implement backpropagate")


if __name__ == "__main__":
    root = MCTSNode(ReasoningState((2, 3, 7, 10), 41))
    c1 = MCTSNode(ReasoningState((2, 7, 30), 41), parent=root, prior=0.8)
    c2 = MCTSNode(ReasoningState((3, 7, 20), 41), parent=root, prior=0.9)
    root.children.extend([c1, c2])
    first = select_ucb1_child(root)
    backpropagate(first, 0.4)
    second = select_ucb1_child(root)
    backpropagate(second, 0.9)
    print("Root visits:", root.visits, "c1 Q:", c1.q_value, "c2 Q:", c2.q_value)

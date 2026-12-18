import math


def validate(namespace):
    ReasoningState = namespace.get("ReasoningState")
    MCTSNode = namespace.get("MCTSNode")
    ucb1_score = namespace.get("ucb1_score")
    select_ucb1_child = namespace.get("select_ucb1_child")
    backpropagate = namespace.get("backpropagate")

    assert isinstance(MCTSNode, type), "Define class 'MCTSNode'."
    for fn_name, fn in (
        ("ucb1_score", ucb1_score),
        ("select_ucb1_child", select_ucb1_child),
        ("backpropagate", backpropagate),
    ):
        assert callable(fn), f"Define function '{fn_name}'."

    try:
        root = MCTSNode(ReasoningState((2, 3, 7, 10), 41))
        c1 = MCTSNode(ReasoningState((2, 7, 30), 41), parent=root, prior=1.0)
        c2 = MCTSNode(ReasoningState((3, 7, 20), 41), parent=root, prior=1.0)
        c3 = MCTSNode(ReasoningState((2, 3, 17), 41), parent=c2, prior=1.0)
        root.children.extend([c1, c2])
        c2.children.append(c3)

        # Unvisited child must return inf and be selected first
        assert math.isinf(ucb1_score(c1)), "Unvisited child must return inf UCB1 score."
        assert select_ucb1_child(root) is c1, "Unvisited child c1 must be selected first."
        backpropagate(c1, 0.8)
        assert c1.visits == 1 and root.visits == 1 and math.isclose(c1.q_value, 0.8, abs_tol=1e-6), (
            "backpropagate(c1, 0.8) must increment c1 and root visits and set q_value=0.8."
        )

        # Second unvisited child c2 must be selected next
        assert select_ucb1_child(root) is c2, "Unvisited child c2 must be selected next."
        backpropagate(c3, 0.2)
        assert c3.visits == 1 and c2.visits == 1 and root.visits == 2, (
            f"Expected c3=1, c2=1, root=2 visits; got c3={c3.visits}, c2={c2.visits}, root={root.visits}."
        )
        assert math.isclose(root.total_value, 1.0, abs_tol=1e-6)
        assert c1.visits == 1, "Backpropagation from c3 must not modify sibling c1."

        # Pure exploitation (c=0) picks highest Q child (c1: 0.8 > c2: 0.2)
        assert select_ucb1_child(root, exploration_weight=0.0) is c1

        # Exact UCB1 numerical formula verification
        for _ in range(8):
            backpropagate(c1, 0.8)
        # Now root.visits=10, c1.visits=9 (Q=0.8), c2.visits=1 (Q=0.2)
        expected_c2_ucb = 0.2 + 2.0 * 1.0 * math.sqrt(math.log(10.0) / 1.0)
        assert math.isclose(ucb1_score(c2, exploration_weight=2.0), expected_c2_ucb, abs_tol=1e-6)
        assert select_ucb1_child(root, exploration_weight=2.0) is c2

        # Empty children raises ValueError
        try:
            select_ucb1_child(c1)
        except ValueError:
            pass
        else:
            raise AssertionError("Expected ValueError when selecting child from childless node.")
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"MCTS node/UCB1 validation failed: {exc}") from exc

    return "Verified! MCTSNode, UCB1 exploration/exploitation balance, and backpropagation behave cleanly."

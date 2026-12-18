def validate(namespace):
    ReasoningState = namespace.get("ReasoningState")
    propose_step_candidates = namespace.get("propose_step_candidates")
    assert callable(propose_step_candidates), "Define 'propose_step_candidates'."

    try:
        root = ReasoningState(numbers=(2, 3, 7, 10), target=41)
        # Determinism check
        c1 = propose_step_candidates(root, num_candidates=4, temperature=0.6, seed=42)
        c2 = propose_step_candidates(root, num_candidates=4, temperature=0.6, seed=42)
        assert isinstance(c1, list) and len(c1) == 4, f"Expected 4 candidates, got {len(c1)}."
        assert c1 == c2, "Same seed must produce deterministic candidate sequence."
        assert len({c.numbers for c in c1}) == 4, "Candidates must be unique without replacement."
        for st in c1:
            assert st.depth == 1 and len(st.numbers) == 3 and len(st.history) == 1

        # Greedy temperature=0 check
        g = propose_step_candidates(root, num_candidates=2, temperature=0.0, seed=42)
        assert len(g) == 2
        best_dist = min(abs(x - 41) for x in g[0].numbers)
        second_dist = min(abs(x - 41) for x in g[1].numbers)
        assert best_dist <= second_dist, "temperature=0.0 must rank candidates by heuristic score descending."

        # Diversity across seeds at higher temperature
        seen_first = {
            propose_step_candidates(root, num_candidates=1, temperature=1.5, seed=s)[0].numbers
            for s in range(10)
        }
        assert len(seen_first) > 1, "Stochastic sampling at temperature=1.5 across seeds must show diversity."

        # Edge cases: terminal pool and oversized num_candidates
        assert propose_step_candidates(ReasoningState((41,), 41), num_candidates=4) == []
        assert propose_step_candidates(root, num_candidates=0) == []
        tiny = ReasoningState((2, 5), 7)
        all_tiny = propose_step_candidates(tiny, num_candidates=20, temperature=0.8, seed=7)
        assert 1 <= len(all_tiny) <= 3 and len({s.numbers for s in all_tiny}) == len(all_tiny)
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"Branch proposal validation failed: {exc}") from exc

    return "Awesome! Seeded stochastic branch proposal generates diverse, unique, valid transitions."

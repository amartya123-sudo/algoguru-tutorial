def validate(namespace):
    ReasoningState = namespace.get("ReasoningState")
    apply_operation = namespace.get("apply_operation")
    assert isinstance(ReasoningState, type), "Define a class named 'ReasoningState'."
    assert callable(apply_operation), "Define a function named 'apply_operation'."

    try:
        s0 = ReasoningState(numbers=[8, 3, 2], target=14)
        assert isinstance(s0.numbers, tuple) and s0.numbers == (8, 3, 2), (
            "ReasoningState must normalize numbers into a tuple of ints."
        )
        assert s0.depth == 0 and s0.history == (), "Initial depth must be 0 and history must be ()."

        # Verify immutability (frozen dataclass or read-only attribute check)
        try:
            s0.depth = 5
            raise AssertionError("ReasoningState must be immutable (frozen=True).")
        except Exception as mut_exc:
            if isinstance(mut_exc, AssertionError):
                raise

        s1 = apply_operation(s0, 0, 1, "-")
        assert s0.depth == 0 and s0.history == (), "apply_operation must not mutate input state."
        assert s1.numbers == (2, 5), f"Expected sorted numbers (2, 5), got {s1.numbers}."
        assert s1.depth == 1, f"Expected depth 1, got {s1.depth}."
        assert s1.history == ("8 - 3 = 5",), f"Unexpected history: {s1.history}."

        s2 = apply_operation(s1, 0, 1, "*")
        assert s2.numbers == (10,) and s2.depth == 2
        assert s2.history == ("8 - 3 = 5", "2 * 5 = 10")

        # Exact integer division check
        s_div = ReasoningState(numbers=(12, 3, 10), target=14)
        s_div_next = apply_operation(s_div, 0, 1, "//")
        assert s_div_next.numbers == (4, 10) and s_div_next.history == ("12 // 3 = 4",)

        # Anti-cheat invalid transition tests
        invalid_cases = [
            (s0, 0, 0, "+"),
            (s0, -1, 1, "+"),
            (s0, 0, 5, "+"),
            (s0, 0, 1, "/"),
            (s0, 1, 0, "-"),   # 3 - 8 <= 0
            (s0, 0, 1, "//"),  # 8 % 3 != 0
            (ReasoningState(numbers=(6, 0), target=6), 0, 1, "//"),
            (ReasoningState(numbers=(4, 4), target=8), 0, 1, "-"),
        ]
        for st, ia, ib, op in invalid_cases:
            try:
                apply_operation(st, ia, ib, op)
            except ValueError:
                pass
            else:
                raise AssertionError(f"Expected ValueError for invalid operation ({ia}, {ib}, {op!r}) on {st.numbers}.")
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"Step 01 validation failed: {exc}") from exc

    return "Great! ReasoningState and deterministic operator transitions enforce all arithmetic invariants."

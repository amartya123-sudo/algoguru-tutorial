def validate(namespace):
    g = namespace.get("greedy_text")
    b = namespace.get("beam_text")
    s = namespace.get("sample_text")

    assert isinstance(g, str) and len(g.strip()) > 0, "greedy_text must be non-empty."
    assert isinstance(b, str) and len(b.strip()) > 0, "beam_text must be non-empty."
    assert isinstance(s, str) and len(s.strip()) > 0, "sample_text must be non-empty."
    return "Great! Comparison of Greedy, Beam Search, and Sampling complete."

def validate(namespace):
    CharTokenizer = namespace.get("CharTokenizer")
    assert isinstance(CharTokenizer, type), "Define a class named 'CharTokenizer'."
    data_dir = namespace.get("DATA_DIR")

    try:
        ordered = CharTokenizer("cab")
        assert ordered.vocab_size == 3, f"Expected vocab_size=3 for 'cab', got {ordered.vocab_size}."
        assert ordered.encode("cba") == [2, 1, 0], (
            f"Expected sorted vocabulary mapping 'a'->0, 'b'->1, 'c'->2; got {ordered.encode('cba')}."
        )
        assert ordered.decode([2, 1, 0]) == "cba", "decode([2, 1, 0]) must return 'cba'."
        assert ordered.encode("") == [] and ordered.decode([]) == "", "Empty string must round-trip cleanly."

        if data_dir is not None and (data_dir / "tiny_corpus.txt").exists():
            corpus = (data_dir / "tiny_corpus.txt").read_text(encoding="utf-8")
            tok = CharTokenizer(corpus)
            assert tok.vocab_size == len(set(corpus)), "vocab_size must equal len(set(corpus))."
            snippet = corpus[:120]
            encoded = tok.encode(snippet)
            assert isinstance(encoded, list) and len(encoded) == len(snippet), (
                "encode() must return one token ID per character."
            )
            assert tok.decode(encoded) == snippet, "decode(encode(snippet)) failed round-trip check."
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"CharTokenizer validation failed: {exc}") from exc

    return "Excellent! CharTokenizer builds a deterministic sorted vocabulary with exact round-trip encoding."

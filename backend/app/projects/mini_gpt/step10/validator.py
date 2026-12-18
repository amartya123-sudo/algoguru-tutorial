import torch


def validate(namespace):
    generate_text = namespace.get("generate_text")
    sample_next_token = namespace.get("sample_next_token")
    CharTokenizer = namespace.get("CharTokenizer")
    MiniGPT = namespace.get("MiniGPT")
    assert callable(generate_text), "Define a function named 'generate_text'."

    try:
        tok = CharTokenizer("abcdefghijklmnopqrstuvwxyz ")
        model = MiniGPT(vocab_size=tok.vocab_size, d_model=32, n_heads=4, n_layers=1, block_size=16)

        # Greedy decoding must be completely deterministic across random seeds
        torch.manual_seed(1)
        g1 = generate_text(model, tok, "hello", max_new_tokens=15, do_sample=False)
        torch.manual_seed(999)
        g2 = generate_text(model, tok, "hello", max_new_tokens=15, do_sample=False)
        assert isinstance(g1, str) and g1.startswith("hello"), (
            "Generated text must start with the input prompt."
        )
        assert len(g1) == len("hello") + 15, (
            f"Expected generated length {len('hello') + 15}, got {len(g1)}."
        )
        assert g1 == g2, "do_sample=False greedy decoding must be deterministic."

        # top_k=1 with sampling must also match greedy decoding
        g_k1 = generate_text(
            model, tok, "hello", max_new_tokens=15, temperature=0.8, top_k=1, do_sample=True
        )
        assert g_k1 == g1, "top_k=1 sampling must always pick the highest-probability token."

        # Nucleus top_p & temperature sampling check
        sampled = generate_text(
            model, tok, "hello", max_new_tokens=12, temperature=0.9, top_k=5, top_p=0.85, do_sample=True
        )
        assert len(sampled) == len("hello") + 12 and sampled.startswith("hello"), (
            "Top-k/top-p sampling must generate max_new_tokens characters."
        )

        # Verify sample_next_token filtering math if defined
        if callable(sample_next_token):
            logits = torch.tensor([[0.0, 5.0, 4.5, -10.0, -10.0]])
            assert int(sample_next_token(logits, do_sample=False).item()) == 1, (
                "sample_next_token(..., do_sample=False) must choose argmax index."
            )
            torch.manual_seed(42)
            picks = {
                int(sample_next_token(logits, temperature=1.0, top_k=2, do_sample=True).item())
                for _ in range(20)
            }
            assert picks.issubset({1, 2}), f"top_k=2 must restrict sampling to indices {{1, 2}}, got {picks}."

            skewed = torch.tensor([[0.0, 10.0, 1.0, -5.0]])
            p_picks = {
                int(sample_next_token(skewed, temperature=1.0, top_p=0.5, do_sample=True).item())
                for _ in range(10)
            }
            assert p_picks == {1}, f"top_p=0.5 on dominant token must select index 1, got {p_picks}."
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"Decoding validation failed: {exc}") from exc

    return "Great! Greedy, temperature, top-k, and nucleus top-p decoding all work properly."

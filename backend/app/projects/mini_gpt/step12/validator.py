import math


def validate(namespace):
    evaluate_fn = namespace.get("evaluate_perplexity_and_attention")
    CharTokenizer = namespace.get("CharTokenizer")
    MiniGPT = namespace.get("MiniGPT")
    data_dir = namespace.get("DATA_DIR")
    assert callable(evaluate_fn), "Define a function named 'evaluate_perplexity_and_attention'."

    try:
        if data_dir is not None and (data_dir / "tiny_corpus.txt").exists():
            text = (data_dir / "tiny_corpus.txt").read_text(encoding="utf-8")
        else:
            text = "Attention lets each token attend to earlier positions cleanly. " * 12

        tok = CharTokenizer(text)
        model = MiniGPT(vocab_size=tok.vocab_size, d_model=64, n_heads=4, n_layers=2, block_size=32)
        val_text = text[-300:]

        report = evaluate_fn(model, tok, val_text, block_size=32, top_k_pairs=5)
        assert isinstance(report, dict), "evaluate_perplexity_and_attention must return a dict."
        for key in ("loss", "perplexity", "top_attended"):
            assert key in report, f"Missing required key '{key}' in returned dictionary."

        loss_val = float(report["loss"])
        ppl_val = float(report["perplexity"])
        assert loss_val > 0.0, f"Expected positive validation loss, got {loss_val}."
        assert math.isclose(ppl_val, math.exp(loss_val), rel_tol=1e-4, abs_tol=1e-2), (
            f"perplexity ({ppl_val}) must equal exp(loss) ({math.exp(loss_val):.6f})."
        )

        top_attended = report["top_attended"]
        assert isinstance(top_attended, list) and len(top_attended) > 0, (
            "top_attended must be a non-empty list of attended token pairs."
        )
        for pair in top_attended:
            assert isinstance(pair, dict), "Each item in top_attended must be a dict."
            q_pos = pair.get("query_pos")
            k_pos = pair.get("key_pos")
            weight = pair.get("weight")
            assert isinstance(q_pos, int) and isinstance(k_pos, int), (
                "Each top_attended item must include integer 'query_pos' and 'key_pos'."
            )
            assert 0 <= k_pos <= q_pos, (
                f"Causal violation in top_attended: key_pos ({k_pos}) > query_pos ({q_pos})."
            )
            assert isinstance(weight, (int, float)) and 0.0 < float(weight) <= 1.0, (
                f"Attention weight must be in (0, 1], got {weight}."
            )
    except AssertionError:
        raise
    except Exception as exc:
        raise AssertionError(f"Evaluation and attention inspection failed: {exc}") from exc

    return "Congratulations! Validation perplexity and causal attention inspector verified."

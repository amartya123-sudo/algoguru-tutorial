def validate(namespace):
    res = namespace.get("train_result")
    ev = namespace.get("eval_results")
    gen = namespace.get("generated_summary")

    assert res is not None, "train_result must not be None."
    assert isinstance(ev, dict) and "eval_loss" in ev, "eval_results must be a dict containing 'eval_loss'."
    assert isinstance(gen, str) and len(gen.strip()) > 0, "generated_summary must be a non-empty string."
    return "Awesome! Model fine-tuned, evaluated, and verified."

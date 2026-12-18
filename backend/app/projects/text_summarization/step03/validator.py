import torch

def validate(namespace):
    tok = namespace.get("tokenizer")
    ids = namespace.get("input_ids")
    mask = namespace.get("attention_mask")
    n_tok = namespace.get("num_tokens")
    dec = namespace.get("decoded")

    assert tok is not None, "Create variable tokenizer."
    assert isinstance(ids, torch.Tensor) and ids.ndim == 2, "input_ids must be a 2D tensor."
    assert isinstance(mask, torch.Tensor) and mask.ndim == 2, "attention_mask must be a 2D tensor."
    assert isinstance(n_tok, int) and n_tok > 0, "num_tokens must be positive."
    assert isinstance(dec, str) and "summarize" in dec.lower(), "decoded text must include 'summarize'."
    return "Awesome! Text tokenized and decoded with T5 task prefix."

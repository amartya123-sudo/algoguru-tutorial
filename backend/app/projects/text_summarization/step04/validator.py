import torch

def validate(namespace):
    out_ids = namespace.get("output_ids")
    summary = namespace.get("summary")
    n_out = namespace.get("num_output_tokens")

    assert isinstance(out_ids, torch.Tensor), "output_ids must be a torch Tensor."
    assert isinstance(summary, str) and len(summary.strip()) > 0, "summary must be a non-empty string."
    assert isinstance(n_out, int) and n_out > 0, "num_output_tokens must be positive."
    return "Superb! Text generated using greedy decoding."

import torch

def validate(namespace):
    model = namespace.get("model")
    logits = namespace.get("logits")
    probabilities = namespace.get("probabilities")
    predicted = namespace.get("predicted")

    assert model is not None, "Create variable model."
    assert logits is not None, "Extract logits from outputs.logits."
    assert probabilities is not None, "Compute probabilities with softmax."
    assert isinstance(probabilities, torch.Tensor), "probabilities must be a torch Tensor."
    assert probabilities.shape[-1] == 2, "Binary classification should yield 2 class probabilities."
    assert predicted is not None, "Compute predicted class index."
    assert abs(probabilities.sum().item() - 1.0) < 0.01, "Softmax probabilities must sum to 1.0."

    return "Great! Manual inference and probability extraction complete."

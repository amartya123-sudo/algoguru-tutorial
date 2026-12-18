from transformers import PreTrainedTokenizerBase, PreTrainedModel
import torch

def validate(namespace):
    required = ["tokenizer", "model", "inputs", "probabilities", "predicted", "label", "results"]
    missing = [name for name in required if name not in namespace]
    assert not missing, "Missing required objects: " + ", ".join(missing)

    assert isinstance(namespace["tokenizer"], PreTrainedTokenizerBase), "tokenizer must be a PreTrainedTokenizerBase."
    assert isinstance(namespace["model"], PreTrainedModel), "model must be a PreTrainedModel."
    assert isinstance(namespace["probabilities"], torch.Tensor), "probabilities must be a torch Tensor."
    assert namespace["label"] in ["POSITIVE", "NEGATIVE"], "label must be POSITIVE or NEGATIVE."
    assert isinstance(namespace["results"], list), "results must be a list."
    assert len(namespace["results"]) == 2, "results must contain 2 predictions."

    return "Congratulations! You completed the Sentiment Analysis project."

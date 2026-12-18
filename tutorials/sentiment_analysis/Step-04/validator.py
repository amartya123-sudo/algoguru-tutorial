from transformers import PreTrainedTokenizerBase

def validate(namespace):
    tokenizer = namespace.get("tokenizer")
    inputs = namespace.get("inputs")

    assert tokenizer is not None, "Create variable tokenizer."
    assert isinstance(tokenizer, PreTrainedTokenizerBase), "tokenizer must be a HuggingFace tokenizer."
    assert inputs is not None, "Tokenize the text into variable inputs."
    assert "input_ids" in inputs, "inputs must contain 'input_ids'."
    assert "attention_mask" in inputs, "inputs must contain 'attention_mask'."
    assert inputs["input_ids"].dim() == 2, "input_ids should have a batch dimension (shape [1, seq_len])."

    return "Excellent! Text tokenized into input_ids and attention_mask."

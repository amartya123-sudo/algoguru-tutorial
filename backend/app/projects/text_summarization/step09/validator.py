def validate(namespace):
    fn = namespace.get("preprocess_function")
    tok_train = namespace.get("tokenized_train")
    tok_test = namespace.get("tokenized_test")

    assert callable(fn), "preprocess_function must be callable."
    assert tok_train is not None, "Create variable tokenized_train."
    assert "input_ids" in tok_train.column_names, "tokenized_train must have 'input_ids'."
    assert "labels" in tok_train.column_names, "tokenized_train must have 'labels'."
    assert len(tok_train[0]["input_ids"]) == 128, "input_ids length must be 128."
    assert len(tok_train[0]["labels"]) == 32, "labels length must be 32."
    return "Awesome! Batch Seq2Seq tokenization completed."

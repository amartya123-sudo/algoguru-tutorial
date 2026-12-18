def validate(namespace):
    tokenize_function = namespace.get("tokenize_function")
    tokenized_dataset = namespace.get("tokenized_dataset")
    small_train = namespace.get("small_train")
    small_test = namespace.get("small_test")

    assert tokenize_function is not None, "Define tokenize_function."
    assert callable(tokenize_function), "tokenize_function must be callable."
    assert tokenized_dataset is not None, "Create variable tokenized_dataset."
    assert small_train is not None, "Create variable small_train."
    assert small_test is not None, "Create variable small_test."
    assert len(small_train) == 500, "small_train should contain 500 samples."
    assert len(small_test) == 100, "small_test should contain 100 samples."
    assert "input_ids" in small_train[0], "small_train samples must contain 'input_ids'."

    return "Excellent! Dataset tokenized and sub-sampled successfully."

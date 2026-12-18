def validate(namespace):
    raw = namespace.get("raw_dataset")
    train = namespace.get("train_data")
    test = namespace.get("test_data")

    assert raw is not None and len(raw) == 100, "raw_dataset must have 100 samples."
    assert train is not None and len(train) == 80, "train_data must have 80 samples."
    assert test is not None and len(test) == 20, "test_data must have 20 samples."
    assert "article" in train.column_names and "summary" in train.column_names, "Dataset must contain 'article' and 'summary' columns."
    return "Great! Parallel summarization dataset built and split."

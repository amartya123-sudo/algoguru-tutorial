def validate(namespace):
    dataset = namespace.get("dataset")
    first_example = namespace.get("first_example")
    num_train = namespace.get("num_train")

    assert dataset is not None, "Create variable dataset using load_dataset."
    assert "train" in dataset, "dataset should contain a 'train' split."
    assert first_example is not None, "Extract first_example from dataset['train'][0]."
    assert "text" in first_example, "first_example must contain 'text'."
    assert "label" in first_example, "first_example must contain 'label'."
    assert num_train is not None, "Store training count in num_train."
    assert isinstance(num_train, int) and num_train > 0, "num_train must be a positive integer."

    return "Great! Dataset loaded and inspected successfully."

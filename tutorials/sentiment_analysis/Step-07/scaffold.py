import datasets

def _mock_load_dataset(path="imdb", *args, **kwargs):
    train_data = {
        "text": [
            "This movie was an absolute masterpiece! Great acting and direction.",
            "Terrible film, completely boring and predictable.",
            "Loved every single minute of this inspiring story.",
            "A complete waste of time. Poor script and acting."
        ] * 6250,
        "label": [1, 0, 1, 0] * 6250
    }
    test_data = {
        "text": [
            "Enjoyed it thoroughly, great visuals.",
            "Boring and drawn out.",
            "Superb performance by the entire cast.",
            "Really bad execution."
        ] * 6250,
        "label": [1, 0, 1, 0] * 6250
    }
    return datasets.DatasetDict({
        "train": datasets.Dataset.from_dict(train_data),
        "test": datasets.Dataset.from_dict(test_data),
    })

datasets.load_dataset = _mock_load_dataset
load_dataset = _mock_load_dataset

{{USER_CODE}}

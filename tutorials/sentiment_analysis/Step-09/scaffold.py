from datasets import Dataset

dummy_data = {"input_ids": [[101, 2023, 102]] * 16, "attention_mask": [[1, 1, 1]] * 16, "label": [1] * 16}
small_train = Dataset.from_dict(dummy_data)
small_test = Dataset.from_dict(dummy_data)

{{USER_CODE}}

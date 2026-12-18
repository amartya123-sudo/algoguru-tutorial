from datasets import Dataset, DatasetDict
from transformers import AutoTokenizer

checkpoint = "distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(checkpoint)

sample_train = {"text": ["Great movie!", "Horrible film.", "Loved it.", "Worst ever."] * 150, "label": [1, 0, 1, 0] * 150}
sample_test = {"text": ["Enjoyed it.", "Boring.", "Superb.", "Bad."] * 30, "label": [1, 0, 1, 0] * 30}
dataset = DatasetDict({"train": Dataset.from_dict(sample_train), "test": Dataset.from_dict(sample_test)})

{{USER_CODE}}

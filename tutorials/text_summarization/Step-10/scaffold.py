from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from datasets import Dataset

checkpoint = "t5-small"
tokenizer = AutoTokenizer.from_pretrained(checkpoint)
model = AutoModelForSeq2SeqLM.from_pretrained(checkpoint)

dummy_data = {
    "input_ids": [[101, 2023, 102]] * 8,
    "attention_mask": [[1, 1, 1]] * 8,
    "labels": [[101, 102]] * 8
}
tokenized_train = Dataset.from_dict(dummy_data)
tokenized_test = Dataset.from_dict(dummy_data)

{{USER_CODE}}

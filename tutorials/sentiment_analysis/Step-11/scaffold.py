from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from datasets import Dataset

checkpoint = "distilbert-base-uncased-finetuned-sst-2-english"
tokenizer = AutoTokenizer.from_pretrained(checkpoint)
model = AutoModelForSequenceClassification.from_pretrained(checkpoint)

dummy_data = {"input_ids": [[101, 2023, 102]] * 8, "attention_mask": [[1, 1, 1]] * 8, "label": [1] * 8}
small_test = Dataset.from_dict(dummy_data)
trainer = Trainer(
    model=model,
    eval_dataset=small_test,
    args=TrainingArguments(output_dir="./eval_results", use_cpu=True),
)

{{USER_CODE}}

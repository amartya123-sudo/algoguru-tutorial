import torch
from datasets import Dataset
from transformers import Trainer, TrainingArguments, AutoModelForSequenceClassification

dummy_data = {"input_ids": [[101, 2023, 102]] * 8, "attention_mask": [[1, 1, 1]] * 8, "label": [1] * 8}
small_train = Dataset.from_dict(dummy_data)
small_test = Dataset.from_dict(dummy_data)

training_args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=1,
    per_device_train_batch_size=4,
    use_cpu=True,
    save_strategy="no",
    logging_steps=1,
)
model = AutoModelForSequenceClassification.from_pretrained(
    "distilbert-base-uncased",
    num_labels=2,
)
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=small_train,
    eval_dataset=small_test,
)

{{USER_CODE}}

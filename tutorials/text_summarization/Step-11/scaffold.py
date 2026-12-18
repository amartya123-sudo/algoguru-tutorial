from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, Seq2SeqTrainer, Seq2SeqTrainingArguments, DataCollatorForSeq2Seq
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

training_args = Seq2SeqTrainingArguments(
    output_dir="./results",
    num_train_epochs=1,
    per_device_train_batch_size=4,
    use_cpu=True,
    save_strategy="no",
    logging_steps=1,
)
data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model)
trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_test,
    tokenizer=tokenizer,
    data_collator=data_collator,
)

{{USER_CODE}}

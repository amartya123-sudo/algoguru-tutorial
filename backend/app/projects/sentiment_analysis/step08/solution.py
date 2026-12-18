def tokenize_function(examples):
    return tokenizer(
        examples["text"],
        truncation=True,
        padding="max_length",
        max_length=128,
    )

tokenized_dataset = dataset.map(tokenize_function, batched=True)

small_train = tokenized_dataset["train"].select(range(500))
small_test = tokenized_dataset["test"].select(range(100))

print("Tokenization complete!")
print("Train samples:", len(small_train))
print("Test samples:", len(small_test))

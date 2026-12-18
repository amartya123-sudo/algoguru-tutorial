def preprocess_function(examples):
    inputs = ["summarize: " + doc for doc in examples["article"]]
    targets = examples["summary"]
    model_inputs = tokenizer(inputs, max_length=128, truncation=True, padding="max_length")
    labels = tokenizer(targets, max_length=32, truncation=True, padding="max_length")
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

tokenized_train = train_data.map(preprocess_function, batched=True)
tokenized_test = test_data.map(preprocess_function, batched=True)

print(f"Train columns: {tokenized_train.column_names}")
print(f"Train size: {len(tokenized_train)}")
print(f"Input IDs shape: {len(tokenized_train[0]['input_ids'])}")
print(f"Labels shape: {len(tokenized_train[0]['labels'])}")

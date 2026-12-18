def validate(namespace):
    train_result = namespace.get("train_result")

    assert train_result is not None, "Call trainer.train() and store in train_result."

    return "Excellent! Model fine-tuned successfully."

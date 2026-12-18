from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments

def validate(namespace):
    args = namespace.get("training_args")
    trainer = namespace.get("trainer")
    collator = namespace.get("data_collator")

    assert isinstance(args, Seq2SeqTrainingArguments), "training_args must be Seq2SeqTrainingArguments."
    assert args.predict_with_generate is True, "predict_with_generate must be True."
    assert isinstance(trainer, Seq2SeqTrainer), "trainer must be Seq2SeqTrainer."
    assert collator is not None, "data_collator must not be None."
    return "Superb! Seq2SeqTrainer configured with hyperparameters."

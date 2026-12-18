from transformers import Trainer, TrainingArguments, PreTrainedModel

def validate(namespace):
    training_args = namespace.get("training_args")
    model = namespace.get("model")
    trainer = namespace.get("trainer")

    assert training_args is not None, "Create variable training_args."
    assert isinstance(training_args, TrainingArguments), "training_args must be TrainingArguments instance."
    assert training_args.num_train_epochs == 1, "num_train_epochs should be 1."
    assert model is not None, "Create variable model."
    assert isinstance(model, PreTrainedModel), "model must be a HuggingFace PreTrainedModel."
    assert trainer is not None, "Create variable trainer."
    assert isinstance(trainer, Trainer), "trainer must be a Trainer instance."

    return "Great! Trainer and hyperparameters configured."

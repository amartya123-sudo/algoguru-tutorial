from transformers import Trainer, TrainingArguments, AutoModelForSequenceClassification

# TODO: Create TrainingArguments into variable training_args
# Set: output_dir="./results", num_train_epochs=1, per_device_train_batch_size=16, per_device_eval_batch_size=16

# TODO: Load "distilbert-base-uncased" with num_labels=2 into variable model

# TODO: Initialize Trainer with model, args=training_args, train_dataset=small_train, eval_dataset=small_test
# Store in variable trainer

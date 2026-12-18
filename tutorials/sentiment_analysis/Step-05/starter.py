from transformers import AutoModelForSequenceClassification
import torch

checkpoint = "distilbert-base-uncased-finetuned-sst-2-english"

# TODO: Load model from checkpoint into variable model

# TODO: Run model(**inputs) inside with torch.no_grad():
# Store in variable outputs

# TODO: Extract logits from outputs.logits

# TODO: Compute probabilities using torch.nn.functional.softmax(logits, dim=-1)

# TODO: Compute predicted class index with torch.argmax(probabilities, dim=-1)

# TODO: Print logits, probabilities, and predicted

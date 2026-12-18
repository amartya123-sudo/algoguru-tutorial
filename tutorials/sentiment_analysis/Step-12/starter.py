from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
import torch

checkpoint = "distilbert-base-uncased-finetuned-sst-2-english"

# TODO 1: Load tokenizer into variable tokenizer

# TODO 2: Load model into variable model

# TODO 3: Tokenize "The customer service was extraordinarily helpful!" into inputs

# TODO 4: Run manual forward pass with torch.no_grad() into outputs

# TODO 5: Calculate softmax probabilities into variable probabilities

# TODO 6: Extract predicted class index into variable predicted

# TODO 7: Map predicted index to label string into variable label

# TODO 8: Create pipeline analyzer and run on a list of 2 custom sentences into results

print("Pipeline complete!")

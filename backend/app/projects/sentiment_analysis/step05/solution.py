from transformers import AutoModelForSequenceClassification
import torch

checkpoint = "distilbert-base-uncased-finetuned-sst-2-english"

model = AutoModelForSequenceClassification.from_pretrained(checkpoint)

with torch.no_grad():
    outputs = model(**inputs)

logits = outputs.logits
probabilities = torch.nn.functional.softmax(logits, dim=-1)
predicted = torch.argmax(probabilities, dim=-1)

print("Logits:", logits)
print("Probabilities:", probabilities)
print("Predicted Class Index:", predicted.item())

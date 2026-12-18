from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
import torch

checkpoint = "distilbert-base-uncased-finetuned-sst-2-english"

tokenizer = AutoTokenizer.from_pretrained(checkpoint)
model = AutoModelForSequenceClassification.from_pretrained(checkpoint)

inputs = tokenizer(
    "The customer service was extraordinarily helpful!",
    return_tensors="pt",
)

with torch.no_grad():
    outputs = model(**inputs)

logits = outputs.logits
probabilities = torch.nn.functional.softmax(logits, dim=-1)
predicted = torch.argmax(probabilities, dim=-1)

id2label = model.config.id2label
label = id2label[predicted.item()]

analyzer = pipeline("text-classification", model=model, tokenizer=tokenizer)
results = analyzer([
    "Fantastic experience from start to finish!",
    "Very disappointed with the outcome.",
])

print(f"Single prediction: {label}")
print("Batch results:", results)
print("Pipeline complete!")

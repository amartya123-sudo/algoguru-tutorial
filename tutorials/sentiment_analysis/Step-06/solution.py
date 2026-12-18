id2label = model.config.id2label

label = id2label[predicted.item()]
confidence = probabilities[0][predicted.item()].item()

print(f"Sentiment: {label} (Confidence: {confidence * 100:.2f}%)")

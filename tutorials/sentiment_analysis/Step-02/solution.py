from transformers import pipeline

analyzer = pipeline("sentiment-analysis")
result = analyzer("I love learning about artificial intelligence!")

print(result)

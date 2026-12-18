texts = [
    "This product is amazing, I highly recommend it!",
    "Terrible experience. Complete waste of money.",
    "The service was fast and the quality was top notch.",
]

results = analyzer(texts)

for text, res in zip(texts, results):
    print(f"Text: '{text}' -> {res['label']} ({res['score']:.4f})")

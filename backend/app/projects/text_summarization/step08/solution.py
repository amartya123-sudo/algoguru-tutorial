from datasets import Dataset

articles = [
    "The stock market rallied today as tech companies reported strong quarterly earnings.",
    "Scientists discovered a new species of deep sea coral in the southern Pacific ocean.",
    "The city council approved new funding to expand bike lanes and public green spaces.",
    "Researchers unveiled a high-capacity sodium battery designed for clean grid storage.",
] * 25

summaries = [
    "Tech earnings drive stock market rally.",
    "New deep sea coral species discovered.",
    "City council approves green transit budget.",
    "New sodium battery developed for grid storage.",
] * 25

raw_dataset = Dataset.from_dict({"article": articles, "summary": summaries})
split = raw_dataset.train_test_split(test_size=0.2, seed=42)
train_data = split["train"]
test_data = split["test"]

print(f"Train samples: {len(train_data)}")
print(f"Test samples: {len(test_data)}")
print(f"Sample article: {train_data[0]['article']}")
print(f"Sample summary: {train_data[0]['summary']}")

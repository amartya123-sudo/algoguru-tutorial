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

# TODO: Create raw_dataset from dict

# TODO: Split into train_data (80%) and test_data (20%) with seed=42

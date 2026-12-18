from datasets import load_dataset

dataset = load_dataset("imdb")

first_example = dataset["train"][0]
num_train = len(dataset["train"])

print("Number of training samples:", num_train)
print("Sample text:", first_example["text"][:100], "...")
print("Sample label:", first_example["label"])

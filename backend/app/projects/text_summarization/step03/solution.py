from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("t5-small")

text = "summarize: The quick brown fox jumps over the lazy dog. It was a beautiful day in the park."
encoding = tokenizer(text, return_tensors="pt", max_length=128, truncation=True)

input_ids = encoding["input_ids"]
attention_mask = encoding["attention_mask"]
num_tokens = input_ids.shape[1]
decoded = tokenizer.decode(input_ids[0], skip_special_tokens=True)

print(f"Input IDs shape: {input_ids.shape}")
print(f"Number of tokens: {num_tokens}")
print(f"Decoded: {decoded}")

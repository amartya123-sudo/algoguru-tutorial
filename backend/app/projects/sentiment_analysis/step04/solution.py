from transformers import AutoTokenizer

checkpoint = "distilbert-base-uncased-finetuned-sst-2-english"

tokenizer = AutoTokenizer.from_pretrained(checkpoint)
inputs = tokenizer("Transformers make Natural Language Processing accessible", return_tensors="pt")

print(inputs["input_ids"])
print(inputs["attention_mask"])

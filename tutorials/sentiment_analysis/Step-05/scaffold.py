import torch
from transformers import AutoTokenizer

checkpoint = "distilbert-base-uncased-finetuned-sst-2-english"
tokenizer = AutoTokenizer.from_pretrained(checkpoint)
inputs = tokenizer("I really enjoyed reading this book!", return_tensors="pt")

{{USER_CODE}}

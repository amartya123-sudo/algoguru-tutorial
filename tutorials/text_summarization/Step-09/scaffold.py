from datasets import Dataset
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("t5-small")
raw = Dataset.from_dict({
    "article": ["AI is transforming technology and science.", "Renewable energy solar panels installed.", "New medical discovery announced.", "Electric cars hit sales record."] * 4,
    "summary": ["AI transforms tech.", "Solar panels installed.", "Medical discovery.", "EV sales record."] * 4
})
split = raw.train_test_split(test_size=0.25, seed=42)
train_data = split["train"]
test_data = split["test"]

{{USER_CODE}}

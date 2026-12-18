from transformers import pipeline
from rouge_score import rouge_scorer

# model and tokenizer are already in scope

# TODO: Define summarize(text, model, tokenizer, max_input=256, max_output=64)

# TODO: Define evaluate_summary(reference, hypothesis)

test_texts = [
    "The city council approved a new budget allocating funding to education and transit.",
    "Astronomers observed a rare cosmic event, capturing images of two merging galaxies.",
]

# TODO: Generate summaries for test_texts and append to results list

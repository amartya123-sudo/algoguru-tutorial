from transformers import pipeline
from rouge_score import rouge_scorer

def summarize(text, model, tokenizer, max_input=256, max_output=64):
    input_text = "summarize: " + text
    inputs = tokenizer(input_text, return_tensors="pt", max_length=max_input, truncation=True)
    output_ids = model.generate(
        inputs["input_ids"],
        max_length=max_output,
        num_beams=4,
        do_sample=False,
    )
    return tokenizer.decode(output_ids[0], skip_special_tokens=True)

def evaluate_summary(reference, hypothesis):
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    scores = scorer.score(reference, hypothesis)
    return {k: round(v.fmeasure, 4) for k, v in scores.items()}

test_texts = [
    "The city council approved a new budget allocating funding to education and transit.",
    "Astronomers observed a rare cosmic event, capturing images of two merging galaxies.",
]

results = []
for text in test_texts:
    summary = summarize(text, model, tokenizer)
    results.append({"input": text, "summary": summary})
    print(f"Input: {text[:60]}...")
    print(f"Summary: {summary}
")

print(f"Generated {len(results)} summaries.")
print("Text Summarization Pipeline Complete!")

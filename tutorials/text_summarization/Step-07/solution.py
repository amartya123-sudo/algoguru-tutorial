from rouge_score import rouge_scorer

scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

reference = "AI has transformed industries including healthcare and autonomous vehicles."
hypothesis = summary_text

scores = scorer.score(reference, hypothesis)
rouge1 = scores["rouge1"].fmeasure
rouge2 = scores["rouge2"].fmeasure
rougeL = scores["rougeL"].fmeasure

print(f"ROUGE-1 F1: {rouge1:.4f}")
print(f"ROUGE-2 F1: {rouge2:.4f}")
print(f"ROUGE-L F1: {rougeL:.4f}")

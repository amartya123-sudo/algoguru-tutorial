from transformers import pipeline

article = """
Artificial intelligence has transformed numerous industries over the past decade.
From healthcare diagnostics to autonomous vehicles, AI systems are becoming
increasingly capable. Deep learning has been particularly successful in image
recognition and natural language processing.
"""

summarizer = pipeline("summarization", model="t5-small", tokenizer="t5-small")
result = summarizer(article, max_length=40, min_length=10, do_sample=False)
summary_text = result[0]["summary_text"]

print(f"Original word count: {len(article.split())}")
print(f"Summary: {summary_text}")
print(f"Summary word count: {len(summary_text.split())}")

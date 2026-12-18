input_text = "summarize: Machine learning is a subset of artificial intelligence that enables systems to learn and improve from experience without being explicitly programmed. It focuses on developing algorithms that can access data and use it to learn for themselves."

inputs = tokenizer(input_text, return_tensors="pt", max_length=256, truncation=True)
output_ids = model.generate(
    inputs["input_ids"],
    max_length=50,
    num_beams=1,
    do_sample=False,
)

summary = tokenizer.decode(output_ids[0], skip_special_tokens=True)
num_output_tokens = output_ids.shape[1]

print(f"Generated summary: {summary}")
print(f"Output tokens: {num_output_tokens}")

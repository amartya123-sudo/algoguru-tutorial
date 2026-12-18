input_text = "summarize: Natural language processing is a branch of AI that helps computers understand, interpret, and generate human language. It powers applications like chatbots, translation, and sentiment analysis."

inputs = tokenizer(input_text, return_tensors="pt", max_length=256, truncation=True)

greedy_ids = model.generate(inputs["input_ids"], max_length=50, num_beams=1, do_sample=False)
greedy_text = tokenizer.decode(greedy_ids[0], skip_special_tokens=True)

beam_ids = model.generate(inputs["input_ids"], max_length=50, num_beams=4, do_sample=False)
beam_text = tokenizer.decode(beam_ids[0], skip_special_tokens=True)

sample_ids = model.generate(inputs["input_ids"], max_length=50, do_sample=True, top_k=50, temperature=0.7)
sample_text = tokenizer.decode(sample_ids[0], skip_special_tokens=True)

print(f"Greedy:   {greedy_text}")
print(f"Beam(4):  {beam_text}")
print(f"Sampling: {sample_text}")

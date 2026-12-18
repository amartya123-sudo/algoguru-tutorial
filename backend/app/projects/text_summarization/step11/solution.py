train_result = trainer.train()
eval_results = trainer.evaluate()

test_inputs = tokenizer(test_article, return_tensors="pt", max_length=128, truncation=True)
gen_ids = model.generate(test_inputs["input_ids"], max_length=32)
generated_summary = tokenizer.decode(gen_ids[0], skip_special_tokens=True)

print(f"Training loss: {train_result.training_loss:.4f}")
print(f"Eval loss: {eval_results['eval_loss']:.4f}")
print(f"Generated summary: {generated_summary}")

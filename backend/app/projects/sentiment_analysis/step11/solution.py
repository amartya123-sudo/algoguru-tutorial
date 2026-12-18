from transformers import pipeline

eval_results = trainer.evaluate()
print("Evaluation Results:", eval_results)

analyzer = pipeline("text-classification", model=model, tokenizer=tokenizer)
prediction = analyzer("This is the best experience I have ever had!")

print("Prediction:", prediction)

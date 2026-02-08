from datasets import load_dataset

# Load GSM8K test split
ds = load_dataset("openai/gsm8k", "main", split="test")  # MIT license

# Take first 25 questions only
prompts = [ex["question"] for ex in ds.select(range(25))]

# Save with separator (important for deterministic slicing)
open("prompts.txt","w").write("\n\n---\n\n".join(prompts))

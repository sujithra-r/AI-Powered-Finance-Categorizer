import pandas as pd
from transformers import pipeline

# 1. Load CSV
df = pd.read_csv("bankstatements.csv")

# 2. Define your categories
categories = [
    "Groceries",
    "Utilities",
    "Entertainment",
    "Subscriptions",
    "Transport",
    "Dining Out",
    "Rent/Bills",
    "Others"
]

# 3. Load zero-shot classification model
classifier = pipeline("zero-shot-classification",
                      model="facebook/bart-large-mnli")

# 4. Function to predict category
def categorize(text):
    if pd.isna(text) or not text.strip():
        return "Others"
    result = classifier(text, candidate_labels=categories)
    return result["labels"][0]

# 5. Apply to Description column
df["Category"] = df["name"].apply(categorize)

# 6. Save new CSV
df.to_csv("categorized_statement.csv", index=False)
print("✅ Categorized file saved as categorized_statement.csv")

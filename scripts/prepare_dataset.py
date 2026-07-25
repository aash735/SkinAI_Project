
import os
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = "data/raw/HAM10000/HAM10000_metadata"
OUTPUT_PATH = "data/processed"

os.makedirs(OUTPUT_PATH, exist_ok=True)

print("Loading metadata...")

df = pd.read_csv(DATA_PATH)

print("Original dataset:", df.shape)

# Remove duplicate lesions from splitting
lesion_df = df.groupby("lesion_id").first().reset_index()

print("Unique lesions:", lesion_df.shape)

# Train-test split (lesion safe)
train_df, temp_df = train_test_split(
    lesion_df,
    test_size=0.2,
    stratify=lesion_df["dx"],
    random_state=42
)

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.5,
    stratify=temp_df["dx"],
    random_state=42
)

train_df.to_csv(f"{OUTPUT_PATH}/train.csv", index=False)
val_df.to_csv(f"{OUTPUT_PATH}/val.csv", index=False)
test_df.to_csv(f"{OUTPUT_PATH}/test.csv", index=False)

print("Train:", train_df.shape)
print("Validation:", val_df.shape)
print("Test:", test_df.shape)

print("Dataset split completed")

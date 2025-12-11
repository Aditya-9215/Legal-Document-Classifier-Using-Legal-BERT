import pandas as pd
import re
from sklearn.model_selection import train_test_split

# FINAL CLASS MAPPING (NUMERIC)
CLASS_MAP = {
    "contract": 0,
    "judgment": 1,
    "petition": 2,
    "fir": 3,
    "criminal": 3,
    "notice": 4,
    "legal_notice": 4
}

def clean_legal_text(text):
    text = str(text).lower()
    text = re.sub(r'page\s+\d+', '', text)
    text = re.sub(r'\n+', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'http\S+', '', text)
    return text.strip()

def infer_label_from_text(title, outcome):
    combined = f"{title} {outcome}".lower()

    if any(k in combined for k in ["contract", "agreement", "bond", "nda"]):
        return 0
    elif any(k in combined for k in ["judgment", "appeal", "court", "bench", "order"]):
        return 1
    elif any(k in combined for k in ["petition", "writ", "plaintiff", "prays"]):
        return 2
    elif any(k in combined for k in ["ipc", "crime", "accused", "fir", "section"]):
        return 3
    elif any(k in combined for k in ["notice", "demand notice", "legal notice"]):
        return 4
    else:
        return None  # Unclassified

def prepare_dataset(input_csv, output_dir="data"):
    df = pd.read_csv(input_csv)

    # Combine title + case text
    df["text"] = df["case_title"].fillna("") + " " + df["case_text"].fillna("")

    # Clean text
    df["text"] = df["text"].apply(clean_legal_text)

    # Infer labels
    df["label"] = df.apply(
        lambda r: infer_label_from_text(r["case_title"], r["case_outcome"]), axis=1
    )

    # Drop unclassified rows
    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)

    df = df[["text", "label"]].sample(frac=1).reset_index(drop=True)

    # Train / Val / Test Split (Stratified)
    train, temp = train_test_split(
        df, test_size=0.2, stratify=df["label"], random_state=42
    )
    val, test = train_test_split(
        temp, test_size=0.5, stratify=temp["label"], random_state=42
    )

    train.to_csv(f"{output_dir}/train.csv", index=False)
    val.to_csv(f"{output_dir}/val.csv", index=False)
    test.to_csv(f"{output_dir}/test.csv", index=False)

    print("✅ DATASET PREPARED SUCCESSFULLY")
    print("Train:", train.shape)
    print("Val:", val.shape)
    print("Test:", test.shape)
    print("\n✅ Class Distribution:")
    print(df["label"].value_counts())

if __name__ == "__main__":
    import sys
    prepare_dataset(sys.argv[1])

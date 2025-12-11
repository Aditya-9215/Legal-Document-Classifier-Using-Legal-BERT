import pandas as pd
from transformers import AutoTokenizer
from datasets import Dataset, DatasetDict
import os

MODEL_NAME = "nlpaueb/legal-bert-base-uncased"
MAX_LENGTH = 512
STRIDE = 128

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def convert_to_chunks_with_docid(csv_path, output_path):
    df = pd.read_csv(csv_path)
    all_input_ids = []
    all_attention_masks = []
    all_labels = []
    all_doc_ids = []

    for doc_idx, row in df.reset_index().iterrows():
        text = str(row["text"])
        label = int(row["label"])
        enc = tokenizer(
            text,
            truncation=True,
            max_length=MAX_LENGTH,
            stride=STRIDE,
            return_overflowing_tokens=True,
            return_attention_mask=True
        )
        for ids, mask in zip(enc["input_ids"], enc["attention_mask"]):
            all_input_ids.append(ids)
            all_attention_masks.append(mask)
            all_labels.append(label)
            all_doc_ids.append(doc_idx)

    ds = Dataset.from_dict({
        "input_ids": all_input_ids,
        "attention_mask": all_attention_masks,
        "label": all_labels,
        "doc_id": all_doc_ids
    })

    # save to disk as a dataset folder
    os.makedirs(output_path, exist_ok=True)
    ds.save_to_disk(output_path)
    print(f"Saved tokenized dataset to {output_path}, rows={len(ds)}")

if __name__ == "__main__":
    convert_to_chunks_with_docid("data/test.csv", "data/test_chunks")
    convert_to_chunks_with_docid("data/train.csv", "data/train_chunks")
    convert_to_chunks_with_docid("data/val.csv", "data/val_chunks")

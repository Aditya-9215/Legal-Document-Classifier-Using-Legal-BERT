# src/evaluate_doc_level.py
import numpy as np
import pandas as pd
import torch
from datasets import load_from_disk
from transformers import AutoModelForSequenceClassification
from sklearn.metrics import classification_report, confusion_matrix
from collections import defaultdict
from tqdm import tqdm
import sys
import os

# =========================
# CONFIG
# =========================

MODEL_PATH = "models/legal-bert-final"   
CHUNKS_PATH = "data/test_chunks"         
TEST_CSV = "data/test.csv"               
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ID2LABEL = {
    0: "Contract",
    1: "Judgment",
    2: "Petition",
    3: "FIR / Criminal",
    4: "Legal Notice"
}

# =========================
# SANITY CHECKS
# =========================

if not os.path.isdir(MODEL_PATH):
    print(f"ERROR: Model folder not found at '{MODEL_PATH}'. Put your trained model there.", file=sys.stderr)
    sys.exit(1)

if not os.path.isdir(CHUNKS_PATH):
    print(f"ERROR: Chunk dataset folder not found at '{CHUNKS_PATH}'.", file=sys.stderr)
    sys.exit(1)

if not os.path.isfile(TEST_CSV):
    print(f"ERROR: Test CSV not found at '{TEST_CSV}'.", file=sys.stderr)
    sys.exit(1)

# =========================
# LOAD MODEL
# =========================

print("✅ Loading trained model...")
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
model.to(DEVICE)
model.eval()

# =========================
# LOAD DATA
# =========================

print("✅ Loading chunked test dataset (must include 'doc_id')...")
test_chunks = load_from_disk(CHUNKS_PATH)

if "doc_id" not in test_chunks.features:
    print("ERROR: 'doc_id' feature not found in chunk dataset. Re-run tokenization with doc_id.", file=sys.stderr)
    print("See tokenize_dataset_with_docid.py for correct tokenization.", file=sys.stderr)
    sys.exit(1)

print("✅ Loading original test CSV...")
test_docs = pd.read_csv(TEST_CSV)

# =========================
# CHUNK-LEVEL PREDICTIONS
# =========================

print("✅ Running chunk-level predictions...")
doc_probs = defaultdict(list)
doc_preds = defaultdict(list)

with torch.no_grad():
    for item in tqdm(test_chunks, desc="Chunks"):
        input_ids = torch.tensor(item["input_ids"]).unsqueeze(0).to(DEVICE)
        attention_mask = torch.tensor(item["attention_mask"]).unsqueeze(0).to(DEVICE)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        probs = torch.softmax(outputs.logits, dim=-1).cpu().numpy()[0]
        pred = int(np.argmax(probs))
        doc_id = int(item["doc_id"])

        doc_probs[doc_id].append(probs)
        doc_preds[doc_id].append(pred)

# =========================
# DOCUMENT-LEVEL AGGREGATION
# =========================

print("✅ Aggregating chunk predictions to document-level...")
y_true = []
y_pred = []

num_docs = len(test_docs)
for doc_id in range(num_docs):
    # true label
    true_label = int(test_docs.iloc[doc_id]["label"])
    y_true.append(true_label)

    # if no chunks exist for this doc (shouldn't happen), fallback to default
    if doc_id not in doc_probs or len(doc_probs[doc_id]) == 0:
        # fallback: predict majority class from training or 0
        y_pred.append(0)
        continue

    # average probabilities across chunks (more stable than majority vote)
    avg_probs = np.mean(np.stack(doc_probs[doc_id], axis=0), axis=0)
    final_label = int(np.argmax(avg_probs))
    y_pred.append(final_label)

y_true = np.array(y_true)
y_pred = np.array(y_pred)

# =========================
# EVALUATION
# =========================

print("\n✅ DOCUMENT-LEVEL CLASSIFICATION REPORT\n")
print(classification_report(
    y_true,
    y_pred,
    labels=list(ID2LABEL.keys()),
    target_names=list(ID2LABEL.values()),
    digits=4
))

print("\n✅ CONFUSION MATRIX (rows=true, cols=predicted)\n")
print(confusion_matrix(y_true, y_pred, labels=list(ID2LABEL.keys())))

print("\n✅ Evaluation finished.")

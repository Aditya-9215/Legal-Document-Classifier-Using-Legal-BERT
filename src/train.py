import torch
import numpy as np
from datasets import load_from_disk
from transformers import (
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    AutoTokenizer,
    DataCollatorWithPadding
)
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

MODEL_NAME = "nlpaueb/legal-bert-base-uncased"
NUM_LABELS = 5

#  Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

#  Dynamic padding collator
data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

#  Load chunked datasets
train_ds = load_from_disk("data/train_chunks")
val_ds = load_from_disk("data/val_chunks")

#  Load model
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=NUM_LABELS
)

#  Metrics 
def compute_metrics(pred):
    labels = pred.label_ids
    preds = np.argmax(pred.predictions, axis=1)

    return {
        "accuracy": accuracy_score(labels, preds),
        "macro_f1": f1_score(labels, preds, average="macro"),
        "precision": precision_score(labels, preds, average="macro"),
        "recall": recall_score(labels, preds, average="macro"),
    }

#  Training Arguments (transformers 4.57+ API compliant)
training_args = TrainingArguments(
    output_dir="models/legal-bert",
    eval_strategy="epoch",
    save_strategy="epoch",
    logging_strategy="steps",
    logging_steps=200,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    num_train_epochs=3,
    learning_rate=2e-5,
    weight_decay=0.01,
    load_best_model_at_end=True,
    metric_for_best_model="macro_f1",
    fp16=torch.cuda.is_available(),
    report_to="none"
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    tokenizer=tokenizer,              # ✅ IMPORTANT
    data_collator=data_collator,      # ✅ THIS IS THE MAIN FIX
    compute_metrics=compute_metrics
)

if __name__ == "__main__":
    trainer.train()
    trainer.save_model("models/legal-bert-final")
    print("✅ Training Complete. Best model saved.")

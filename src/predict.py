import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_PATH = "models/legal-bert-final"
MODEL_NAME = "nlpaueb/legal-bert-base-uncased"
MAX_LENGTH = 512
STRIDE = 128

ID2LABEL = {
    0: "Contract",
    1: "Judgment",
    2: "Petition",
    3: "FIR / Criminal",
    4: "Legal Notice"
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("✅ Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

print("✅ Loading trained model...")
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
model.to(device)
model.eval()

def chunk_text(text):
    tokens = tokenizer(
        text,
        truncation=True,
        max_length=MAX_LENGTH,
        stride=STRIDE,
        return_overflowing_tokens=True,
        return_attention_mask=True
    )
    input_ids = tokens["input_ids"]
    attention_masks = tokens["attention_mask"]
    return input_ids, attention_masks

def predict_document(text: str):
    input_ids_list, attention_list = chunk_text(text)

    all_probs = []

    with torch.no_grad():
        for ids, mask in zip(input_ids_list, attention_list):
            input_ids = torch.tensor(ids).unsqueeze(0).to(device)
            attention_mask = torch.tensor(mask).unsqueeze(0).to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            probs = torch.softmax(outputs.logits, dim=-1).cpu().numpy()[0]
            all_probs.append(probs)

    avg_probs = np.mean(np.stack(all_probs), axis=0)
    final_label_id = int(np.argmax(avg_probs))
    final_label = ID2LABEL[final_label_id]
    confidence = float(avg_probs[final_label_id])

    return {
        "label": final_label,
        "confidence": round(confidence, 4)
    }

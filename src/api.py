from fastapi import FastAPI
from pydantic import BaseModel
from src.predict import predict_document

app = FastAPI(
    title="Legal Document Classifier API",
    description="Legal-BERT based multi-class legal document classification",
    version="1.0"
)

class LegalDocRequest(BaseModel):
    text: str

@app.get("/")
def home():
    return {
        "message": "Legal Document Classification API is running",
        "classes": ["Contract", "Judgment", "Petition", "FIR / Criminal", "Legal Notice"]
    }

@app.post("/predict")
def predict(doc: LegalDocRequest):
    result = predict_document(doc.text)
    return result

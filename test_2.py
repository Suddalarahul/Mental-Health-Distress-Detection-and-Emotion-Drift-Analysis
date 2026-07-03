import torch
from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification,
    AutoTokenizer,
    AutoModelForSequenceClassification
)

# ===============================
# DEVICE (NO PRINT)
# ===============================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ===============================
# MODEL NAMES / PATHS
# ===============================
DISTRESS_MODEL_PATH = r"C:\Users\sribh\Downloads\distress_distilbert-20251221T100617Z-3-001\distress_distilbert"   # or your fine-tuned model path
EMOTION_MODEL = "j-hartmann/emotion-english-distilroberta-base"

# ===============================
# LABEL MAP
# ===============================
distress_labels = {
    0: "Drug and Alcohol",
    1: "Early Life",
    2: "Psychological Stressors"
}

# ===============================
# LOAD DISTRESS MODEL
# ===============================
distress_tokenizer = DistilBertTokenizerFast.from_pretrained(DISTRESS_MODEL_PATH)
distress_model = DistilBertForSequenceClassification.from_pretrained(
    DISTRESS_MODEL_PATH,
    num_labels=3
).to(device)
distress_model.eval()

# ===============================
# LOAD EMOTION MODEL
# ===============================
emotion_tokenizer = AutoTokenizer.from_pretrained(EMOTION_MODEL)
emotion_model = AutoModelForSequenceClassification.from_pretrained(
    EMOTION_MODEL,
    use_safetensors=True
).to(device)
emotion_model.eval()

emotion_labels = emotion_model.config.id2label

# ===============================
# USER INPUT
# ===============================
text = input("\nEnter your sentence: ").strip()

# ===============================
# DISTRESS PREDICTION
# ===============================
enc = distress_tokenizer(
    text,
    return_tensors="pt",
    truncation=True,
    padding=True,
    max_length=256
).to(device)

with torch.no_grad():
    out = distress_model(**enc)

distress_id = torch.argmax(out.logits, dim=1).item()
distress_label = distress_labels[distress_id]

# ===============================
# EMOTION PREDICTION
# ===============================
enc_em = emotion_tokenizer(
    text,
    return_tensors="pt",
    truncation=True,
    padding=True,
    max_length=256
).to(device)

with torch.no_grad():
    emo_out = emotion_model(**enc_em)

probs = torch.softmax(emo_out.logits, dim=1)[0]
dominant_emotion = emotion_labels[int(torch.argmax(probs))]

# ===============================
# FINAL OUTPUT
# ===============================
print("\n===============================")
print("🧠 Mental Health Distress Result")
print("===============================")
print(f"Predicted Category: {distress_label}")

print("\n===============================")
print("🎭 Emotion Analysis")
print("===============================")
print(f"Dominant Emotion: {dominant_emotion.capitalize()}")

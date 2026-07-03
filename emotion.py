# ===============================
# IMPORTS
# ===============================
import os
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from time import time
import numpy as np

# ===============================
# DEVICE
# ===============================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ===============================
# PATHS
# ===============================
INPUT_FILE = r"C:\Users\sribh\Downloads\Rahul_outputs\raw_with_predictions.csv"
OUTPUT_FILE = r"C:\Users\sribh\Downloads\Rahul_outputs\raw_with_predictions_and_emotions.csv"

# ===============================
# LOAD DATA
# ===============================
df = pd.read_csv(INPUT_FILE)
df = df[df["text"].astype(str).str.strip() != ""]
df.reset_index(drop=True, inplace=True)

TOTAL = len(df)
print(f"✅ Loaded {TOTAL} posts for emotion extraction")

# ===============================
# LOAD EMOTION MODEL (SAFE)
# ===============================
print("Loading emotion model safely (safetensors)...")

EMOTION_MODEL = "j-hartmann/emotion-english-distilroberta-base"

tokenizer = AutoTokenizer.from_pretrained(EMOTION_MODEL)

model = AutoModelForSequenceClassification.from_pretrained(
    EMOTION_MODEL,
    use_safetensors=True   # 🔥 FIX FOR TORCH ERROR
)

model.to(device)
model.eval()

emotion_labels = model.config.id2label
print("Emotion labels:", emotion_labels)

# ===============================
# EMOTION PREDICTION FUNCTION
# ===============================
def predict_emotions(texts, batch_size=32):
    all_scores = []
    total = len(texts)
    start_time = time()

    for i in range(0, total, batch_size):
        batch = texts[i:i + batch_size]

        enc = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt"
        )
        enc = {k: v.to(device) for k, v in enc.items()}

        with torch.no_grad():
            outputs = model(**enc)
            probs = torch.softmax(outputs.logits, dim=1)

        all_scores.extend(probs.cpu().numpy())

        # -------- PROGRESS --------
        processed = min(i + batch_size, total)
        elapsed = time() - start_time
        speed = processed / elapsed if elapsed > 0 else 0

        print(
            f"Processed: {processed}/{total} | "
            f"Speed: {speed:.1f} posts/sec | "
            f"Elapsed: {elapsed/60:.1f} min",
            end="\r"
        )

    print("\n✅ Emotion extraction completed")
    return np.array(all_scores)

# ===============================
# RUN EMOTION EXTRACTION
# ===============================
print("🎭 Extracting emotions...")
emotion_scores = predict_emotions(
    df["text"].tolist(),
    batch_size=32
)

# ===============================
# ADD EMOTION COLUMNS
# ===============================
for idx, label in emotion_labels.items():
    df[label.lower()] = emotion_scores[:, idx]

# ===============================
# SAVE OUTPUT
# ===============================
df.to_csv(OUTPUT_FILE, index=False)

print("\n✅ DONE")
print(f"📁 Output saved to: {OUTPUT_FILE}")

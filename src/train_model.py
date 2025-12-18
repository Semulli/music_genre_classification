import os
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    ConfusionMatrixDisplay
)

# =========================
# 🔑 PATH CONFIG
# =========================
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "features.csv")
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")

GENRES = ["rock", "jazz", "classical", "hiphop"]

# =========================
# 📥 LOAD DATA
# =========================
data = pd.read_csv(DATA_PATH)

print("📊 Dataset shape:", data.shape)
print(data.head())

if data.empty:
    raise ValueError("❌ Dataset is empty! features.csv has no data.")

# =========================
# 🎯 FEATURES / LABEL
# =========================
X = data.drop("label", axis=1)
y = data["label"]

# =========================
# 📊 SCALING
# =========================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# =========================
# ✂️ TRAIN / TEST SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# =========================
# 🤖 MODEL TRAINING
# =========================
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# =========================
# 🧪 EVALUATION
# =========================
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print("\n✅ Accuracy:", accuracy)

print("\n📄 Classification Report:")
print(classification_report(y_test, y_pred, target_names=GENRES))

# =========================
# 📊 CONFUSION MATRIX
# =========================
ConfusionMatrixDisplay.from_estimator(
    model,
    X_test,
    y_test,
    display_labels=GENRES,
    cmap="Blues"
)

plt.title("Confusion Matrix - Music Genre Classification")
plt.tight_layout()
plt.show()

# =========================
# 💾 SAVE MODEL + SCALER
# =========================
joblib.dump(
    {
        "model": model,
        "scaler": scaler
    },
    MODEL_PATH
)

print(f"\n💾 Model and scaler saved to: {MODEL_PATH}")

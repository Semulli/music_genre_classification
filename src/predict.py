import joblib
from feature_extraction import extract_features

GENRES = ["rock", "jazz", "classical", "hiphop"]

bundle = joblib.load("model.pkl")
model = bundle["model"]
scaler = bundle["scaler"]

file_path = "data/GTZAN/rock/rock.00000.wav"

features = extract_features(file_path).reshape(1, -1)
features = scaler.transform(features)  # 🔥 ƏSAS FƏRQ BURADIR

prediction = model.predict(features)

print("Predicted genre:", GENRES[prediction[0]])

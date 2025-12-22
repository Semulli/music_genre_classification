import os
import random
import joblib
import librosa
import sounddevice as sd
from feature_extraction import extract_features

GENRES = ["rock", "jazz", "classical", "hiphop"]

model = joblib.load("model.pkl")

BASE_DATA_PATH = "data/GTZAN"

random_genre = random.choice(GENRES)
genre_folder = os.path.join(BASE_DATA_PATH, random_genre)

wav_files = [f for f in os.listdir(genre_folder) if f.endswith(".wav")]
random_song = random.choice(wav_files)

file_path = os.path.join(genre_folder, random_song)

print(f"🔊 Playing: {random_genre} / {random_song}")

y, sr = librosa.load(file_path, duration=5)
sd.play(y, sr)
sd.wait()

features = extract_features(file_path).reshape(1, -1)

prediction = model.predict(features)
print("🎵 Predicted genre:", GENRES[prediction[0]])

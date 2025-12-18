import os
import librosa
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "data", "GTZAN")

genres = ["rock", "jazz", "classical", "hiphop"]

rows = []

print("DATASET PATH:", DATASET_PATH)
print("FOUND FOLDERS:", os.listdir(DATASET_PATH))

for genre in genres:
    genre_path = os.path.join(DATASET_PATH, genre)
    print("\nGENRE:", genre)

    if not os.path.exists(genre_path):
        print("❌ Folder not found:", genre_path)
        continue

    for file in os.listdir(genre_path):
        if not file.endswith(".wav"):
            continue

        file_path = os.path.join(genre_path, file)
        print("Processing:", file_path)

        try:
            y, sr = librosa.load(file_path, duration=30)

            zcr = np.mean(librosa.feature.zero_crossing_rate(y))
            sc = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))
            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
            mfcc_mean = np.mean(mfcc, axis=1)

            row = [zcr, sc] + mfcc_mean.tolist() + [genre]
            rows.append(row)

        except Exception as e:
            print("🔥 ERROR:", file_path)
            print(e)

# 🔥 HEADER
columns = (
    ["zcr", "spectral_centroid"]
    + [f"mfcc_{i}" for i in range(1, 14)]
    + ["label"]
)

df = pd.DataFrame(rows, columns=columns)

OUTPUT_PATH = os.path.join(BASE_DIR, "data", "features.csv")
df.to_csv(OUTPUT_PATH, index=False)

print("\n✅ FEATURES SAVED:", OUTPUT_PATH)
print("Final shape:", df.shape)

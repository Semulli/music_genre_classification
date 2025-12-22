import utils.session
import librosa
import numpy as np

def extract_features(file_path):
    y, sr = librosa.load(file_path, duration=30)

    zcr = np.mean(librosa.feature.zero_crossing_rate(y))

    spectral_centroid = np.mean(
        librosa.feature.spectral_centroid(y=y, sr=sr)
    )

    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    mfccs_mean = np.mean(mfccs, axis=1)

    return np.hstack([zcr, spectral_centroid, mfccs_mean])

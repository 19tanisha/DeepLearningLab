import librosa
import numpy as np
from tqdm import tqdm
import os

def extract_audio_features(path):
    y, sr = librosa.load(path, sr=22050)
    
    # 40 mel-coefficients (music fingerprint)
    mel = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    return np.mean(mel, axis=1)

if __name__ == "__main__":
    input_folder = "./data/audio"
    output_folder = "./data/features/audio"
    os.makedirs(output_folder, exist_ok=True)

    for f in os.listdir(input_folder):
        if f.endswith(".mp3") or f.endswith(".wav"):
            print("Processing:", f)
            emb = extract_audio_features(os.path.join(input_folder, f))
            np.save(os.path.join(output_folder, f.replace(".mp3", ".npy").replace(".wav", ".npy")), emb)

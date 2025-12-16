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
    PROJ_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    input_folder = os.path.join(PROJ_DIR, "data", "audio")
    output_folder = os.path.join(PROJ_DIR, "data", "features", "audio")

    os.makedirs(output_folder, exist_ok=True)

    for filename in tqdm(os.listdir(input_folder)):
        if filename.endswith(".mp3") or filename.endswith(".wav"):
            try:
                input_path = os.path.join(input_folder, filename)
                output_path = os.path.join(output_folder, os.path.splitext(filename)[0] + ".npy")

                y, sr = librosa.load(input_path, sr=22050)
                mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
                
                np.save(output_path, mfcc)
                print(f"Extracted features for {filename} and saved to {output_path}")
            except Exception as e:
                print(f"Error processing {filename}: {e}")

if __name__ == '__main__':
    main()
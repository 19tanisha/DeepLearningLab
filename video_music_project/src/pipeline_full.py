import os
import numpy as np
import torch
from moviepy.editor import VideoFileClip, AudioFileClip
import librosa
import cv2
from PIL import Image
import open_clip

#####################################
# CONFIG
#####################################
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PROJ_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(PROJ_DIR, "model.pth")

VIDEO_FOLDER = os.path.join(PROJ_DIR, "data", "videos")
AUDIO_FOLDER = os.path.join(PROJ_DIR, "data", "audio")
FEATURE_VID_FOLDER = os.path.join(PROJ_DIR, "data", "features", "videos")
FEATURE_AUD_FOLDER = os.path.join(PROJ_DIR, "data", "features", "audio")


############################################################
# 1) VIDEO EMBEDDING (CLIP)
############################################################
def extract_video_embedding(video_path, sample_rate=1):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)

    embeddings = []
    frame_id = 0

    model, _, preprocess = open_clip.create_model_and_transforms(
        'ViT-B-32', pretrained='laion2b_s34b_b79k'
    )
    model = model.to(DEVICE)
    model.eval()

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_id % int(fps * sample_rate) == 0:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(frame_rgb)
            img_tensor = preprocess(pil_img).unsqueeze(0).to(DEVICE)

            with torch.no_grad():
                emb = model.encode_image(img_tensor)
                embeddings.append(emb.cpu().numpy())
        frame_id += 1

    cap.release()
    if len(embeddings) == 0:
        raise Exception("No frames extracted")
    return np.mean(np.vstack(embeddings), axis=0)


############################################################
# 2) AUDIO EMBEDDING (MFCC)
############################################################
def extract_audio_embedding(path):
    y, sr = librosa.load(path, sr=22050)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    return np.mean(mfcc, axis=1)


############################################################
# 3) MATCHING MODEL
############################################################
class MatchingModel(torch.nn.Module):
    def __init__(self, d_v, d_a):
        super().__init__()
        self.mlp = torch.nn.Sequential(
            torch.nn.Linear(d_v + d_a, 256),
            torch.nn.ReLU(),
            torch.nn.Linear(256, 64),
            torch.nn.ReLU(),
            torch.nn.Linear(64, 1)
        )

    def forward(self, v, a):
        x = torch.cat([v, a], dim=1)
        return self.mlp(x)


############################################################
# 4) VIDEO + AUDIO COMBINER
############################################################
def merge_video_audio(video_path, audio_path, output="final.mp4"):
    print(f"🎬 Combining video+song → {output}")
    v = VideoFileClip(video_path)
    a = AudioFileClip(audio_path).subclip(0, v.duration)
    final_video = v.set_audio(a)
    final_video.write_videofile(output)
    return output


############################################################
# PIPELINE
############################################################
def run_pipeline(video_name):
    ##########################################
    # STEP A — Load / generate video features
    ##########################################
    video_path = os.path.join(VIDEO_FOLDER, video_name)
    emb_path = os.path.join(FEATURE_VID_FOLDER, video_name.replace(".mp4", ".npy"))

    if os.path.exists(emb_path):
        print("📦 Found cached video embedding:", emb_path)
        video_emb = np.load(emb_path)
    else:
        print("🧠 Extracting video embedding...")
        video_emb = extract_video_embedding(video_path)
        np.save(emb_path, video_emb)

    ##########################################
    # STEP B — Extract all audio embeddings
    ##########################################
    song_files = [f for f in os.listdir(AUDIO_FOLDER) if f.endswith((".mp3", ".wav"))]
    song_embs = []

    for song in song_files:
        song_path = os.path.join(AUDIO_FOLDER, song)
        emb_path = os.path.join(FEATURE_AUD_FOLDER, song.replace(".mp3", ".npy").replace(".wav", ".npy"))

        if os.path.exists(emb_path):
            emb = np.load(emb_path)
        else:
            print("🎵 Extracting:", song)
            emb = extract_audio_embedding(song_path)
            np.save(emb_path, emb)

        song_embs.append(emb)

    ###################################################
    # STEP C — Load trained model & score each song
    ###################################################
    d_v = len(video_emb)
    d_a = len(song_embs[0])

    model = MatchingModel(d_v, d_a)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()

    video_tensor = torch.FloatTensor(video_emb).unsqueeze(0).to(DEVICE)

    scores = []
    for emb in song_embs:
        audio_tensor = torch.FloatTensor(emb).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            pred = model(video_tensor, audio_tensor).item()
        scores.append(pred)

    ###################################################
    # STEP D — Pick the best song
    ###################################################
    best_idx = int(np.argmax(scores))
    best_song = song_files[best_idx]

    print("\n====================== RESULTS ======================")
    print("Video:", video_name)
    for name, s in zip(song_files, scores):
        print(f" -> {name}: {round(s, 3)}")
    print("🎯 Best match:", best_song)
    print("====================================================\n")

    ###################################################
    # STEP E — Produce final mp4
    ###################################################
    output_name = f"recommended_{video_name}"
    merge_video_audio(video_path, os.path.join(AUDIO_FOLDER, best_song), output_name)
    print("💾 Final output saved:", output_name)


if __name__ == "__main__":
    video_to_process = "video1.mp4"  # change this name
    run_pipeline(video_to_process)
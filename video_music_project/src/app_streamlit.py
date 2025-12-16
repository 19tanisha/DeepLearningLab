import streamlit as st
import os
import numpy as np
import torch
import librosa
import open_clip
import cv2
from PIL import Image
from moviepy.editor import VideoFileClip, AudioFileClip

#########################################
# CONFIG
#########################################
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PROJ_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(PROJ_DIR, "model.pth")
AUDIO_FOLDER = os.path.join(PROJ_DIR, "data", "audio")
TMP_FOLDER = os.path.join(PROJ_DIR, "tmp")
os.makedirs(TMP_FOLDER, exist_ok=True)

#########################################
# MODEL
#########################################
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


#########################################
# FEATURE EXTRACTORS
#########################################
@st.cache_resource
def load_clip():
    model, _, preprocess = open_clip.create_model_and_transforms(
        'ViT-B-32', pretrained='laion2b_s34b_b79k'
    )
    model.to(DEVICE)
    model.eval()
    return model, preprocess


def extract_video_embedding(video_path, sample_rate=1):
    model, preprocess = load_clip()

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)

    embs = []
    f_index = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if f_index % int(fps * sample_rate) == 0:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(frame_rgb)
            tensor = preprocess(pil_img).unsqueeze(0).to(DEVICE)

            with torch.no_grad():
                emb = model.encode_image(tensor).cpu().numpy()
                embs.append(emb)
        f_index += 1

    cap.release()
    return np.mean(np.vstack(embs), axis=0)


def extract_audio_embedding(audio_path):
    y, sr = librosa.load(audio_path, sr=22050)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    return np.mean(mfcc, axis=1)


#########################################
# COMBINE VIDEO + AUDIO
#########################################
def merge_video_audio(video_path, audio_path, output):
    v = VideoFileClip(video_path)
    a = AudioFileClip(audio_path).subclip(0, v.duration)
    final = v.set_audio(a)
    final.write_videofile(output)
    return output


#########################################
# LOAD MODEL
#########################################
@st.cache_resource
def load_trained_model():
    try:
        d_v = 512  # For ViT-B-32
        d_a = 40   # For MFCCs
        model = MatchingModel(d_v, d_a)
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
        model.to(DEVICE)
        model.eval()
        return model
    except FileNotFoundError:
        st.error(f"Model file not found at {MODEL_PATH}. Please run `src/train_model.py` to train and save the model.")
        st.stop()
    except Exception as e:
        st.error(f"An error occurred while loading the model: {e}")
        st.stop()


#########################################
# STREAMLIT UI
#########################################
st.title("🎬 Video–Music Recommender AI")

st.markdown("""
Upload a video, and the AI will:
1. Extract visual features
2. Compare with available songs
3. Recommend the best one
4. Generate a final merged MP4
""")

model_trained = load_trained_model()

uploaded_video = st.file_uploader("📹 Upload a MP4 video", type=["mp4"])

if uploaded_video:
    tmp_video_path = os.path.join(TMP_FOLDER, uploaded_video.name)
    with open(tmp_video_path, "wb") as f:
        f.write(uploaded_video.getbuffer())

    st.video(tmp_video_path)

    # Extract video features
    st.info("Extracting video embeddings...")
    try:
        with st.spinner("Analyzing video..."):
            v_emb = extract_video_embedding(tmp_video_path)
    except Exception as e:
        st.error(f"An error occurred during video feature extraction: {e}")
        st.stop()

    # Load songs from folder
    song_names = [f for f in os.listdir(AUDIO_FOLDER) if f.endswith((".mp3", ".wav"))]

    if not song_names:
        st.warning(f"No audio files found in {AUDIO_FOLDER}. Please add some .mp3 or .wav files.")
        st.stop()

    scores = []

    st.subheader("🎧 Audio candidates:")
    for song in song_names:
        try:
            audio_path = os.path.join(AUDIO_FOLDER, song)
            emb = extract_audio_embedding(audio_path)

            # infer score
            with torch.no_grad():
                v = torch.FloatTensor(v_emb).unsqueeze(0).to(DEVICE)
                a = torch.FloatTensor(emb).unsqueeze(0).to(DEVICE)
                score = model_trained(v, a).item()

            scores.append(score)
            st.write(f"**{song}** → Score: `{score:.3f}`")
        except Exception as e:
            st.warning(f"Could not process and score '{song}': {e}")

    if not scores:
        st.error("Could not score any of the audio files.")
        st.stop()

    # Top result
    best_idx = int(np.argmax(scores))
    best_song = song_names[best_idx]

    st.success(f"⭐ Best Song: **{best_song}**")

    # Generate the final combined video
    if st.button("▶ Generate Final Video"):
        try:
            out_path = os.path.join(TMP_FOLDER, f"final_{uploaded_video.name}")
            with st.spinner("Generating final video... this may take a moment."):
                merge_video_audio(tmp_video_path, os.path.join(AUDIO_FOLDER, best_song), out_path)
            st.video(out_path)
            st.download_button("⬇️ Download Final Video", open(out_path, "rb"), file_name="final_output.mp4")
        except Exception as e:
            st.error(f"An error occurred while generating the final video: {e}")
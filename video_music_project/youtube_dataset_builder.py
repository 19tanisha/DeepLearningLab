import os
import json
import yt_dlp
import numpy as np
from src.extract_audio_features import extract_audio_features
from src.extract_video_features import extract_video_embedding
from googleapiclient.discovery import build

FFMPEG_PATH = r"C:\ffmpeg\bin\ffmpeg.exe"
FFPROBE_PATH = r"C:\ffmpeg\bin\ffprobe.exe"

# -------------------------
# CONFIG
# -------------------------
API_KEY = "AIzaSyCPOnPeO_3h8zYCSEZaZi_MsLDrgs24nGI"

VIDEO_DIR = "./data/videos"
AUDIO_DIR = "./data/audio"
FEAT_VIDEO_DIR = "./data/features/videos"
FEAT_AUDIO_DIR = "./data/features/audio"
PAIRS_FILE = "./data/pairs.json"

os.makedirs(VIDEO_DIR, exist_ok=True)
os.makedirs(AUDIO_DIR, exist_ok=True)
os.makedirs(FEAT_VIDEO_DIR, exist_ok=True)
os.makedirs(FEAT_AUDIO_DIR, exist_ok=True)


# ------------------------------------------------------------------------------
# 1) FETCH VIDEO METADATA FROM YOUTUBE
# ------------------------------------------------------------------------------
def search_youtube_shorts(query="dance edits", max_results=20):
    youtube = build("youtube", "v3", developerKey=API_KEY)
    
    request = youtube.search().list(
        part="id",
        q=query,
        type="video",
        videoDuration="short",
        maxResults=max_results
    )
    response = request.execute()

    video_ids = [item["id"]["videoId"] for item in response["items"]]
    return video_ids


def fetch_youtube_stats(video_ids):
    youtube = build("youtube", "v3", developerKey=API_KEY)

    request = youtube.videos().list(
        part="statistics,snippet",
        id=",".join(video_ids)
    )
    response = request.execute()

    stats = {}
    for item in response["items"]:
        vid = item["id"]
        s = item["statistics"]

        stats[vid] = {
            "title": item["snippet"]["title"],
            "likes": int(s.get("likeCount", 0)),
            "views": int(s.get("viewCount", 0)),
            "comments": int(s.get("commentCount", 0)),
        }
    return stats


# ------------------------------------------------------------------------------
# 2) DOWNLOAD VIDEO USING yt-dlp
# ------------------------------------------------------------------------------
def download_video(video_id):
    url = f"https://www.youtube.com/watch?v={video_id}"
    
    out_path = os.path.join(VIDEO_DIR, f"{video_id}.mp4")

    ydl_opts = {
    "format": "mp4",
    "outtmpl": out_path,
    "quiet": True,
    "ffmpeg_location": FFMPEG_PATH,
}

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])

    return out_path


# ------------------------------------------------------------------------------
# 3) EXTRACT AUDIO USING yt-dlp
# ------------------------------------------------------------------------------
def extract_audio(video_id):
    url = f"https://www.youtube.com/watch?v={video_id}"
    audio_path = os.path.join(AUDIO_DIR, f"{video_id}.mp3")

    ydl_opts = {
    "format": "bestaudio",
    "outtmpl": audio_path,
    "quiet": True,
    "ffmpeg_location": FFMPEG_PATH,
    "postprocessors": [{
        "key": "FFmpegExtractAudio",
        "preferredcodec": "mp3",
        "preferredquality": "192",
    }],
}

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])

    return audio_path


# ------------------------------------------------------------------------------
# 4) COMPUTE ENGAGEMENT SCORE (1–5)
# ------------------------------------------------------------------------------
def compute_rating(likes, views, comments):
    # Weighted score
    raw = likes * 0.6 + comments * 0.3 + views * 0.1

    # Normalize to 1–5
    return max(1, min(5, int(raw / (raw + 5000) * 5)))


# ------------------------------------------------------------------------------
# 5) MAIN FUNCTION — BUILD DATASET ENTRY
# ------------------------------------------------------------------------------
def process_video(video_id, stats):
    print(f"Processing {video_id} ...")

    video_path = download_video(video_id)
    audio_path = extract_audio(video_id)

    # Feature extraction using your existing functions
    v_feat = extract_video_embedding(video_path)
    a_feat = extract_audio_features(audio_path)

    v_file = os.path.join(FEAT_VIDEO_DIR, f"{video_id}.npy")
    a_file = os.path.join(FEAT_AUDIO_DIR, f"{video_id}.npy")

    np.save(v_file, v_feat)
    np.save(a_file, a_feat)

    # Compute engagement rating
    score = compute_rating(
        stats["likes"],
        stats["views"],
        stats["comments"]
    )

    return (v_file, a_file, score)


# ------------------------------------------------------------------------------
# 6) BUILD THE FULL DATASET
# ------------------------------------------------------------------------------
def build_dataset(query="dance edit", max_videos=20):
    video_ids = search_youtube_shorts(query, max_videos)
    stats = fetch_youtube_stats(video_ids)

    pairs = []

    for vid in video_ids:
        metadata = stats[vid]
        entry = process_video(vid, metadata)
        pairs.append(entry)

    # Save dataset
    with open(PAIRS_FILE, "w") as f:
        json.dump(pairs, f, indent=4)

    print("\nDataset created!")
    return pairs

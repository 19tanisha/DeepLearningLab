import numpy as np
import torch
from train_model import MatchingModel
import os

device = "cuda" if torch.cuda.is_available() else "cpu"

def predict(video_emb, song_embs, model_path="model.pth"):
    d_video = len(video_emb)
    d_audio = len(song_embs[0])
    
    model = MatchingModel(d_video, d_audio)
    PROJ_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model.load_state_dict(torch.load(os.path.join(PROJ_DIR, model_path), map_location=device))
    model.to(device)
    model.eval()

    scores = []
    video_t = torch.FloatTensor(video_emb).unsqueeze(0).to(device)

    for s in song_embs:
        s_t = torch.FloatTensor(s).unsqueeze(0).to(device)
        with torch.no_grad():
            score = model(video_t, s_t).item()
        scores.append(score)

    return scores
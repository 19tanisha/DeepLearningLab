import cv2
import torch
import numpy as np
from tqdm import tqdm
import os
import open_clip
from PIL import Image

# Load CLIP image encoder
device = "cuda" if torch.cuda.is_available() else "cpu"

model, _, preprocess = open_clip.create_model_and_transforms(
    'ViT-B-32', pretrained='laion2b_s34b_b79k'
)
model.to(device)
model.eval()

def extract_video_embedding(video_path, sample_rate=1):
    """
    Extracts embeddings for frames in video.
    sample_rate = 1 → capture 1 frame per second
    """
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)

    embeddings = []
    frame_id = 0
    
    while True:
        ret, frame = cap.read()
        if not ret: break
        
        # capture frame every N seconds
        if frame_id % int(fps * sample_rate) == 0:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(frame_rgb)
            img_tensor = preprocess(pil_img).unsqueeze(0).to(device)

            
            with torch.no_grad():
                emb = model.encode_image(img_tensor)
                embeddings.append(emb.cpu().numpy())

        frame_id += 1
    
    cap.release()

    if len(embeddings) == 0:
        return None
    
    return np.mean(np.vstack(embeddings), axis=0)

def main():
    PROJ_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    input_folder = os.path.join(PROJ_DIR, "data", "videos")
    output_folder = os.path.join(PROJ_DIR, "data", "features", "videos")

    os.makedirs(output_folder, exist_ok=True)

    model, preprocess = load_clip_model()

    for filename in tqdm(os.listdir(input_folder)):
        if filename.endswith(".mp4"):
            try:
                input_path = os.path.join(input_folder, filename)
                output_path = os.path.join(output_folder, os.path.splitext(filename)[0] + ".npy")

                embeddings = extract_video_features(input_path, model, preprocess)
                
                np.save(output_path, embeddings)
                print(f"Extracted features for {filename} and saved to {output_path}")
            except Exception as e:
                print(f"Error processing {filename}: {e}")

if __name__ == '__main__':
    main()
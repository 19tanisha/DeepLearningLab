import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
import glob
from sklearn.model_selection import train_test_split

device = "cuda" if torch.cuda.is_available() else "cpu"

###########################
# Dataset
###########################
class PairDataset(Dataset):
    def __init__(self, pairs):
        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        video_vec, audio_vec, label = self.pairs[idx]
        return torch.FloatTensor(video_vec), torch.FloatTensor(audio_vec), torch.FloatTensor([label])

###########################
# Model: Simple MLP
###########################
class MatchingModel(nn.Module):
    def __init__(self, d_video, d_audio):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(d_video + d_audio, 256),
            nn.ReLU(),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, 1)  # score
        )

    def forward(self, v, a):
        x = torch.cat([v, a], dim=1)
        return self.mlp(x)

###########################
# Load features + ratings
###########################
def load_pairs():
    # JSON or CSV annotations later
    # For now — dummy manual labels
    # Format: (video.npy, audio.npy, score)
    
    # >>> YOU fill this later <<<
    # e.g. 3 = good match, 1 = bad
    pairs = [
        ("video1.npy", "Mayya mayya.npy", 5),
        ("video2.npy", "sahiba karoke.npy", 2),
        ("video2.npy", "Mayya mayya.npy", 4),
    ]

    data = []
    for vfile, sfile, score in pairs:
        v = np.load(f"./data/features/videos/{vfile}")
        s = np.load(f"./data/features/audio/{sfile}")
        data.append((v, s, float(score)))

    return data


###########################
# Train pipeline
###########################
if __name__ == "__main__":
    data = load_pairs()

    train, test = train_test_split(data, test_size=0.2, random_state=42)

    train_ds = PairDataset(train)
    train_loader = DataLoader(train_ds, batch_size=8, shuffle=True)

    d_video = len(train[0][0])
    d_audio = len(train[0][1])
    
    model = MatchingModel(d_video, d_audio).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-4)
    loss_fn = nn.MSELoss()

    for epoch in range(50):
        model.train()
        for v, a, y in train_loader:
            v, a, y = v.to(device), a.to(device), y.to(device)

            pred = model(v, a)
            loss = loss_fn(pred, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        print("Epoch", epoch, "loss:", loss.item())

    torch.save(model.state_dict(), "model.pth")

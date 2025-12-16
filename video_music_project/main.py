from youtube_dataset_builder import build_dataset

pairs = build_dataset(query="bollywood dance", max_videos=50)

print("Generated pairs:")
for p in pairs:
    print(p)
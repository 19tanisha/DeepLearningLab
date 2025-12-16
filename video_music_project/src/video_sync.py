import os
from moviepy.editor import VideoFileClip, AudioFileClip

def merge(video_path, song_path, output="final.mp4"):
    print("🔄 Loading video...")
    v = VideoFileClip(video_path)

    print("🎵 Loading audio...")
    a = AudioFileClip(song_path)

    # trim audio to video length
    a = a.subclip(0, v.duration)

    print("🎬 Merging...")
    final = v.set_audio(a)

    print("💾 Exporting final video...")
    final.write_videofile(output)

if __name__ == "__main__":
    # CHANGE THESE 3 LINES WITH YOUR FILE NAMES
    PROJ_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    video_path = os.path.join(PROJ_DIR, "data", "videos", "video1.mp4")
    song_path  = os.path.join(PROJ_DIR, "data", "audio", "Mayya mayya.mp3")
    output     = os.path.join(PROJ_DIR, "output_video.mp4")

    merge(video_path, song_path, output)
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
    video_path = "./data/videos/video1.mp4"
    song_path  = "./data/audio/Mayya mayya.mp3"
    output     = "output_video.mp4"

    merge(video_path, song_path, output)

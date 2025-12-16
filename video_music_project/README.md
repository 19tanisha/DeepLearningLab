# Video-Music Recommender AI

This project is a video-music recommender system that uses AI to find the best music to accompany a given video. The system extracts visual features from the video and audio features from a library of songs, then uses a trained model to score the compatibility between the video and each song. The song with the highest score is recommended and can be merged with the video to create a final output file.

## How it Works

The project is divided into several key components:

- **Feature Extraction**:

  - **Video**: Visual features are extracted from video frames using a pre-trained CLIP model (`ViT-B-32`). The embeddings are then averaged to create a single feature vector for the entire video.
  - **Audio**: Audio features are extracted from songs using Mel-Frequency Cepstral Coefficients (MFCCs). The coefficients are averaged to create a feature vector for each song.

- **Compatibility Model**:

  - A simple Multi-Layer Perceptron (MLP) is trained to predict a compatibility score between a video and a song. The model takes the concatenated feature vectors of the video and song as input and outputs a single score.

- **Inference and Recommendation**:

  - When a new video is uploaded, its visual features are extracted and compared against the pre-extracted features of all songs in the library. The trained model assigns a compatibility score to each video-song pair, and the song with the highest score is recommended.

- **Video and Audio Merging**:
  - The recommended song is merged with the original video to create a new video file with the selected music as the soundtrack.

## Project Structure

The project is organized into the following files and directories:

- **`data/`**: Contains the raw data and extracted features.

  - **`audio/`**: Stores the music files (MP3, WAV).
  - **`videos/`**: Stores the video files (MP4).
  - **`features/`**: Contains the extracted feature vectors.
    - **`audio/`**: Stores the `.npy` files for audio features.
    - **`videos/`**: Stores the `.npy` files for video features.

- **`src/`**: Contains the source code for the project.

  - **`app_streamlit.py`**: The main application file, which creates a web-based UI using Streamlit for uploading videos and getting recommendations.
  - **`extract_video_features.py`**: A script to extract visual features from videos and save them as `.npy` files.
  - **`extract_audio_features.py`**: A script to extract audio features from songs and save them as `.npy` files.
  - **`train_model.py`**: The script for training the compatibility model.
  - **`inference.py`**: A script to perform inference and get compatibility scores for a given video and a set of songs.
  - **`pipeline_full.py`**: A full pipeline script that runs the entire process from feature extraction to recommendation.
  - **`video_sync.py`**: A utility script to merge a video and a song.

- **`model.pth`**: The trained model weights.

## How to Run the Project

To run the project, follow these steps:

1. **Install Dependencies**:

   - Make sure you have Python installed, then install the required libraries using pip:
     ```
     pip install -r requirements.txt
     ```

2. **Prepare the Data**:

   - Place your video files in the `data/videos/` directory.
   - Place your music files in the `data/audio/` directory.

3. **Extract Features**:

   - Run the feature extraction scripts to generate the feature vectors for your videos and songs:
     ```
     python src/extract_video_features.py
     python src/extract_audio_features.py
     ```

4. **Train the Model**:

   - Run the training script to train the compatibility model:
     ```
     python src/train_model.py
     ```
   - This will create a `model.pth` file with the trained model weights.

5. **Run the Application**:
   - To start the Streamlit application, run the following command:
     ```
     streamlit run src/app_streamlit.py
     ```
   - This will open a web browser with the application's UI, where you can upload a video and get a music recommendation.

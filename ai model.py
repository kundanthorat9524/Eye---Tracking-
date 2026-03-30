"""
Downloads the MediaPipe Face Landmarker model required for eye tracking.
Run this ONCE before using main.py.
"""
import urllib.request
import os
import sys

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "face_landmarker.task")

def download_model():
    if os.path.exists(MODEL_PATH):
        print(f"Model already exists at: {MODEL_PATH}")
        return
    print("Downloading face_landmarker.task model (~29 MB)...")
    def progress(block_num, block_size, total_size):
        downloaded = block_num * block_size
        pct = min(downloaded * 100 / total_size, 100) if total_size > 0 else 0
        sys.stdout.write(f"\r  Progress: {pct:.1f}%")
        sys.stdout.flush()
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH, reporthook=progress)
    print(f"\nDone! Model saved to: {MODEL_PATH}")

if __name__ == "__main__":
    download_model()

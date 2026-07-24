"""Downloads MediaPipe's FaceLandmarker task bundle into the Android assets
folder. Used by the on-device active liveness challenge (blink/turn
detection) in the Android app -- see ChallengeController.kt.
"""
import hashlib
import os
import urllib.request

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_PATH = os.path.join(PROJECT_ROOT, "android_app", "app", "src", "main", "assets", "face_landmarker.task")


def main():
    print(f"Downloading {MODEL_URL} ...")
    urllib.request.urlretrieve(MODEL_URL, OUT_PATH)
    size = os.path.getsize(OUT_PATH)
    sha256 = hashlib.sha256(open(OUT_PATH, 'rb').read()).hexdigest()
    print(f"Saved to {OUT_PATH} ({size} bytes, sha256={sha256})")


if __name__ == "__main__":
    main()

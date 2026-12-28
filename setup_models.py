"""Download the Google MediaPipe models (about 24 MB). The YOLO model downloads itself on first run."""
import os
import urllib.request

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
MODELS = {
    "hand_landmarker.task": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
    "selfie_multiclass_256x256.tflite": "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite",
}
if __name__ == "__main__":
    os.makedirs(HERE, exist_ok=True)
    for name, url in MODELS.items():
        dst = os.path.join(HERE, name)
        if os.path.exists(dst):
            print("have", name)
        else:
            urllib.request.urlretrieve(url, dst)
            print("saved", name)

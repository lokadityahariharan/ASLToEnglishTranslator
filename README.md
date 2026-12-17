# ASL ⇄ English Translator

A two-way American Sign Language translator built in Python.

- **ASL → English:** point your webcam at your hand and sign a letter. MediaPipe tracks 21 hand landmarks, which are normalized relative to the wrist and classified by a k-nearest-neighbors model trained on our own data.
- **English → ASL:** type a word and the app shows it spelled out letter by letter in ASL hand signs.

🎥 **Demo video:** https://youtu.be/if99hBVKzZo

Built as a term project for CMU's 15-112 (Fundamentals of Programming and Computer Science), Spring 2025.

## How it works

| File | What it does |
| --- | --- |
| `Starter.py` | The app: UI, screens, and a background thread that reads webcam frames so the interface stays smooth |
| `ASLto.py` | Turns a camera frame into a predicted letter (MediaPipe landmarks → wrist-normalized → KNN) |
| `TranslatetoASL.py` | Maps typed text to ASL hand-sign images in `ASL handlib/` |
| `Data Collection.py` | Opens the webcam; press a letter key (A–Z) to record labeled hand-landmark samples to `asl_data.csv` |
| `Data Training.py` | Trains the KNN classifier (k = 3) on `asl_data.csv` and saves `asl_knn_model.pkl` |

## Run it

Requires Python 3.9–3.12 (the pinned MediaPipe version doesn't support 3.13) and a webcam.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python Starter.py
```

If the saved model fails to load (for example, because of a scikit-learn version mismatch), retrain it in a few seconds:

```sh
python "Data Training.py"
```

## Team

- **Lokaditya Hariharan:** wrote half of the ASL → English pipeline and the basis of the starter code
- **Veyd:** wrote English → ASL, collected the training data, and wrote the other half of ASL → English
- **Declan:** designed and built the UI for all three screens

## Credits

- [MediaPipe Hands](https://developers.google.com/mediapipe) for hand-landmark detection
- [CMU Graphics](https://academy.cs.cmu.edu/desktop) for the UI
- Claude was used for UI layout math and brainstorming; GitHub Copilot helped with style fixes, threading the video feed, and the training script

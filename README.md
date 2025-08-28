# ASL Alphabet Hand Sign Recognizer

This app uses MediaPipe Hands and a simple KNN classifier to recognize American Sign Language (ASL) letters A–Z from a webcam in real-time. It debounces predictions and lets you build words interactively.

## Requirements
- Python 3.10+ (Windows compatible)
- A working webcam

Install dependencies:

```bash
pip install -r requirements.txt
```

If you face issues installing `mediapipe` on Windows, upgrade pip and wheel and try again:

```bash
python -m pip install --upgrade pip wheel setuptools
pip install mediapipe==0.10.14
```

## Run

```bash
python app.py --camera 0
```

- Change `--camera` if your webcam is not at index 0.

## Modes and Controls

- Predict/Record toggle: `M`
- Quit: `Q`
- Change target letter: `[` and `]`

### Record mode
Collect training samples per letter. The app stores normalized 3D hand landmarks as `.npy` arrays under `dataset/<LETTER>/`.

- Save current sample: `R`
- Train model (KNN): `T`

Tips:
- Capture 50–100 diverse samples for each letter (different orientations, lighting).
- After recording multiple letters, press `T` to train. A validation accuracy is printed.

### Predict mode
Make predictions with the trained model and build words.

- Commit current stable letter: `Space`
- Delete last character: `Backspace`
- Add space: `Enter`

The UI shows:
- Current mode and whether the model is loaded
- Target letter (for record mode)
- Current built word
- Latest prediction and confidence

## How it works
- MediaPipe Hands extracts 21 hand landmarks (x, y, z).
- Landmarks are translated so the wrist is at the origin, then scaled by hand bounding extent to achieve approximate scale invariance.
- The flattened 63-dim vector is fed to a KNN classifier (k=7, distance weighting).
- A small debounce window stabilizes predictions before committing a character.

## Notes
- Some ASL letters rely on motion or both hands and may be ambiguous with a single static frame and one hand (e.g., J, Z). This demo focuses on single-hand static postures.
- You can swap the classifier (e.g., SVC, RandomForest) as long as it implements `predict_proba`.

## Troubleshooting
- If `cv2` or `mediapipe` are "not resolved" in editors, they will be available at runtime after installing requirements.
- If the camera doesn't open, try another `--camera` index or close other apps using the webcam.

## License
Andrew

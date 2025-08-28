import os
import time
import string
import argparse
from collections import deque
from dataclasses import dataclass
from typing import Optional

# Avoid TensorFlow import from mediapipe.tasks optional deps (fixes protobuf errors on some setups)
os.environ.setdefault("MEDIAPIPE_SKIP_TF_IMPORT", "1")

import sys
import cv2
import mediapipe as mp
import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from joblib import dump, load


def _app_base_dir() -> str:
    # When frozen by PyInstaller, write next to the executable; otherwise next to the script
    if getattr(sys, 'frozen', False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.abspath(__file__))


ALPHABET = list(string.ascii_uppercase)
BASE_DIR = _app_base_dir()
MODEL_PATH = os.path.join(BASE_DIR, "models", "knn_asl.joblib")
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
WINDOW_TITLE = "HandSign By Andrew"


@dataclass
class PredictionResult:
    letter: str
    confidence: float


def ensure_dirs():
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    os.makedirs(DATASET_DIR, exist_ok=True)


def _calc_font_params(frame_width: int):
    # Smaller, more compact font sizing
    base_scale = frame_width / 1280.0
    font_scale = max(0.35, min(0.7, 0.55 * base_scale + 0.25))
    thickness = 2 if frame_width >= 1200 else 1
    line_gap = int(14 * font_scale + 4)
    return font_scale, thickness, line_gap


def _wrap_lines(lines, max_width, font_scale, thickness):
    wrapped = []
    for line in lines:
        words = line.split(' ')
        current = ''
        for word in words:
            test = word if current == '' else current + ' ' + word
            (tw, _), _ = cv2.getTextSize(test, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
            if tw <= max_width:
                current = test
            else:
                if current:
                    wrapped.append(current)
                current = word
        if current:
            wrapped.append(current)
    return wrapped


def draw_ui(frame, text_lines, compact: bool = False):
    h, w = frame.shape[:2]
    font_scale, thickness, line_gap = _calc_font_params(w)
    margin = 8 if compact else 10
    max_text_width = w - 2 * margin

    # Wrap lines so they don't overflow the frame width
    lines = _wrap_lines(text_lines, max_text_width, font_scale, thickness)

    # Compute background height
    line_height = int(20 * font_scale) + line_gap
    max_lines = 5 if compact else len(lines)
    lines = lines[:max_lines]
    bg_height = margin + len(lines) * line_height + margin

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, bg_height), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.4 if compact else 0.5, frame, 0.6 if compact else 0.5, 0, frame)

    y = margin + int(16 * font_scale)
    for line in lines:
        cv2.putText(frame, line, (margin, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
        y += line_height


def try_open_camera(index: int) -> Optional[cv2.VideoCapture]:
    # Try common Windows backends in order
    backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
    for backend in backends:
        cap = cv2.VideoCapture(index, backend)
        if cap.isOpened():
            # Test read
            ok, _ = cap.read()
            if ok:
                print(f"Camera opened: index={index}, backend={backend}")
                return cap
            cap.release()
    print(f"Failed to open camera at index {index} with backends {backends}")
    return None


class HandLandmarkExtractor:
    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(static_image_mode=False,
                                         max_num_hands=1,
                                         min_detection_confidence=0.5,
                                         min_tracking_confidence=0.5)
        self.drawer = mp.solutions.drawing_utils
        # Some older mediapipe builds may not have drawing_styles
        self.drawer_styles = getattr(mp.solutions, 'drawing_styles', None)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.hands.close()

    @staticmethod
    def _normalize_landmarks(landmarks: np.ndarray) -> np.ndarray:
        base = landmarks[0]  # wrist
        translated = landmarks - base
        scale = np.linalg.norm(np.max(translated, axis=0) - np.min(translated, axis=0))
        if scale < 1e-6:
            scale = 1.0
        normalized = translated / scale
        return normalized.reshape(-1)

    def process(self, frame_bgr):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb)
        if not results.multi_hand_landmarks:
            return None, frame_bgr
        hand_landmarks = results.multi_hand_landmarks[0]

        # Draw landmarks (fallback if styles unavailable)
        if self.drawer_styles is not None:
            self.drawer.draw_landmarks(
                frame_bgr,
                hand_landmarks,
                self.mp_hands.HAND_CONNECTIONS,
                self.drawer_styles.get_default_hand_landmarks_style(),
                self.drawer_styles.get_default_hand_connections_style(),
            )
        else:
            self.drawer.draw_landmarks(
                frame_bgr,
                hand_landmarks,
                self.mp_hands.HAND_CONNECTIONS,
            )

        lm = []
        for p in hand_landmarks.landmark:
            lm.append([p.x, p.y, p.z])
        lm = np.array(lm, dtype=np.float32)
        features = self._normalize_landmarks(lm)
        return features, frame_bgr


class Predictor:
    def __init__(self, model_path: str = MODEL_PATH):
        self.model_path = model_path
        self.model = None

    def load(self) -> bool:
        if not os.path.exists(self.model_path):
            return False
        self.model = load(self.model_path)
        return True

    def predict(self, features: np.ndarray) -> Optional[PredictionResult]:
        if self.model is None:
            return None
        if hasattr(self.model, 'predict_proba'):
            probs = self.model.predict_proba([features])[0]
            idx = int(np.argmax(probs))
            return PredictionResult(ALPHABET[idx], float(probs[idx]))
        pred = self.model.predict([features])[0]
        return PredictionResult(str(pred), 1.0)


class ModelTrainer:
    def __init__(self, dataset_dir: str = DATASET_DIR, model_path: str = MODEL_PATH):
        self.dataset_dir = dataset_dir
        self.model_path = model_path

    def _load_dataset(self):
        X, y = [], []
        for letter in ALPHABET:
            folder = os.path.join(self.dataset_dir, letter)
            if not os.path.isdir(folder):
                continue
            for fname in os.listdir(folder):
                if not fname.endswith(".npy"):
                    continue
                arr = np.load(os.path.join(folder, fname))
                X.append(arr)
                y.append(letter)
        if not X:
            return None, None
        return np.array(X, dtype=np.float32), np.array(y)

    def train(self) -> float:
        X, y = self._load_dataset()
        if X is None:
            raise RuntimeError("No dataset found. Collect samples first (press R in app).")
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
        model = KNeighborsClassifier(n_neighbors=7, weights="distance")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_val)
        acc = accuracy_score(y_val, y_pred)
        dump(model, self.model_path)
        return float(acc)

    @staticmethod
    def save_sample(letter: str, features: np.ndarray, dataset_dir: str = DATASET_DIR):
        letter_dir = os.path.join(dataset_dir, letter)
        os.makedirs(letter_dir, exist_ok=True)
        ts = int(time.time() * 1000)
        path = os.path.join(letter_dir, f"{ts}.npy")
        np.save(path, features)


class DebouncedLetter:
    def __init__(self, window_size: int = 8, min_confidence: float = 0.75, stability_threshold: int = 5):
        self.window_size = window_size
        self.min_confidence = min_confidence
        self.stability_threshold = stability_threshold
        self.letters = deque(maxlen=window_size)

    def update(self, pred: Optional[PredictionResult]) -> Optional[str]:
        if pred is None or pred.confidence < self.min_confidence:
            self.letters.append("?")
        else:
            self.letters.append(pred.letter)
        if len(self.letters) < self.window_size:
            return None
        filtered = [c for c in self.letters if c != "?"]
        if not filtered:
            return None
        candidate = max(set(filtered), key=filtered.count)
        if filtered[-self.stability_threshold :].count(candidate) >= max(2, self.stability_threshold - 1):
            return candidate
        return None


def run_app(camera_index: int = 0):
    ensure_dirs()

    cap = try_open_camera(camera_index)
    if cap is None:
        print("Cannot open camera. Try a different --camera index, or check privacy settings.")
        print("Windows: Settings > Privacy & security > Camera > Allow apps to access camera")
        return

    predictor = Predictor()
    model_loaded = predictor.load()

    word = []
    last_committed = ""
    mode = "predict"
    current_label_idx = 0
    debouncer = DebouncedLetter()
    is_fullscreen = True
    show_help = True
    last_frame_shape = None

    help_lines = [
        "Keys: Q quit | M toggle mode | [ / ] change letter | C cycle camera | F fullscreen | H hide help",
        "Record mode: R save sample | T train model",
        "Predict mode: Space commit letter | Backspace delete | Enter add space",
    ]

    # Create window and set fullscreen by default
    cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(WINDOW_TITLE, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    with HandLandmarkExtractor() as extractor:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("Empty frame received. Reinitializing camera...")
                cap.release()
                time.sleep(0.3)
                cap = try_open_camera(camera_index)
                if cap is None:
                    break
                continue
            frame = cv2.flip(frame, 1)
            last_frame_shape = frame.shape[:2]

            features, frame = extractor.process(frame)

            header = [f"Mode: {mode.upper()} | Model: {'LOADED' if model_loaded else 'NOT LOADED'}",
                      f"Target letter: {ALPHABET[current_label_idx]} | Word: {''.join(word) if word else '(empty)'}",
                      f"Camera index: {camera_index}"]

            pred_text = "Prediction: (no hand)"
            commit_candidate: Optional[str] = None
            if features is not None:
                if mode == "predict" and model_loaded:
                    result = predictor.predict(features)
                    if result is not None:
                        pred_text = f"Prediction: {result.letter} ({result.confidence:.2f})"
                        commit_candidate = debouncer.update(result)
                elif mode == "record":
                    pred_text = f"Recording samples for: {ALPHABET[current_label_idx]}"
            else:
                debouncer.update(None)

            if commit_candidate and commit_candidate != last_committed:
                last_committed = commit_candidate

            # When help is hidden, show only minimal header and prediction in compact mode
            lines_to_draw = header + [pred_text] + (help_lines if show_help else [])
            draw_ui(frame, lines_to_draw, compact=not show_help)
            cv2.imshow(WINDOW_TITLE, frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break

            if key == ord('m'):
                mode = 'record' if mode == 'predict' else 'predict'
                last_committed = ""

            if key == ord('['):
                current_label_idx = (current_label_idx - 1) % len(ALPHABET)
            if key == ord(']'):
                current_label_idx = (current_label_idx + 1) % len(ALPHABET)

            if key == ord('c'):
                cap.release()
                camera_index = (camera_index + 1) % 5
                print(f"Switching to camera index {camera_index}")
                cap = try_open_camera(camera_index)
                if cap is None:
                    print("Failed to switch camera. Reverting to index 0.")
                    camera_index = 0
                    cap = try_open_camera(camera_index)
                    if cap is None:
                        break

            if key == ord('f'):
                is_fullscreen = not is_fullscreen
                if is_fullscreen:
                    cv2.setWindowProperty(WINDOW_TITLE, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
                else:
                    cv2.setWindowProperty(WINDOW_TITLE, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)
                    # Resize to a reasonable window size based on the current frame
                    if last_frame_shape is not None:
                        fh, fw = last_frame_shape
                        target_w = min(1280, max(800, int(fw * 0.9)))
                        target_h = int(target_w * fh / max(1, fw))
                        cv2.resizeWindow(WINDOW_TITLE, target_w, target_h)
                        cv2.moveWindow(WINDOW_TITLE, 60, 40)

            if key == ord('h'):
                show_help = not show_help

            if mode == 'record':
                if key == ord('r') and features is not None:
                    ModelTrainer.save_sample(ALPHABET[current_label_idx], features)
                if key == ord('t'):
                    try:
                        acc = ModelTrainer().train()
                        model_loaded = predictor.load()
                        print(f"Model trained. Validation accuracy: {acc:.3f}")
                    except Exception as e:
                        print(f"Training error: {e}")

            if mode == 'predict' and model_loaded:
                if key == 32:  # space
                    if last_committed:
                        word.append(last_committed)
                        last_committed = ""
                if key in (8, 127) and word:  # backspace
                    word.pop()
                if key in (13, 10):  # enter
                    word.append(' ')

    cap.release()
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="ASL Letters real-time recognizer")
    parser.add_argument("--camera", type=int, default=0, help="Camera index (default 0)")
    args = parser.parse_args()
    run_app(args.camera)


if __name__ == "__main__":
    main()

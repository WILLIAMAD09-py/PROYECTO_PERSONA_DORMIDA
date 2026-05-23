"""
detector.py — Lógica de visión computacional
Detecta si los ojos están cerrados usando MediaPipe FaceLandmarker (API 0.10+).
"""

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python.vision import FaceLandmarkerOptions, FaceLandmarker
from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode
import time
import numpy as np
import urllib.request
import os

# ──────────────────────────────────────────────
#  Índices de los landmarks de los ojos
#  (MediaPipe Face Mesh, 478 puntos en la nueva API)
# ──────────────────────────────────────────────
LEFT_EYE  = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33,  160, 158, 133, 153, 144]

# ──────────────────────────────────────────────
#  Parámetros de detección
# ──────────────────────────────────────────────
EAR_THRESHOLD   = 0.22
CLOSED_SECONDS  = 2.5
FRAME_SKIP      = 2

# Ruta local del modelo
MODEL_PATH = "face_landmarker.task"
MODEL_URL  = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"


def _download_model():
    """Descarga el modelo si no existe."""
    if not os.path.exists(MODEL_PATH):
        print("⬇  Descargando modelo de MediaPipe (≈ 6 MB)… solo la primera vez.")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("✔  Modelo descargado.")


def eye_aspect_ratio(landmarks, eye_indices, img_w, img_h):
    """
    Calcula el Eye Aspect Ratio (EAR).
    EAR ≈ 0.30 con ojos abiertos, < 0.22 con ojos cerrados.
    """
    pts = []
    for idx in eye_indices:
        lm = landmarks[idx]
        pts.append(np.array([lm.x * img_w, lm.y * img_h]))

    A = np.linalg.norm(pts[1] - pts[5])
    B = np.linalg.norm(pts[2] - pts[4])
    C = np.linalg.norm(pts[0] - pts[3])

    ear = (A + B) / (2.0 * C) if C > 0 else 0.0
    return ear


class SleepDetector:
    """Captura video y analiza si el usuario se está quedando dormido."""

    def __init__(self):
        _download_model()

        self.cap = None
        self._frame_bytes = None
        self._lock = __import__("threading").Lock()

        self._status = {
            "face_detected": False,
            "eyes_closed":   False,
            "ear":           0.0,
            "alert":         False,
            "closed_time":   0.0,
        }

        self._eyes_closed_since = None
        self._frame_count       = 0

        # Configurar FaceLandmarker (nueva API 0.10+)
        options = FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=VisionTaskRunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.6,
            min_face_presence_confidence=0.6,
            min_tracking_confidence=0.6,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        self._detector = FaceLandmarker.create_from_options(options)

    # ──────────────────────────────────────────
    #  Hilo de captura
    # ──────────────────────────────────────────
    def start(self):
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        while True:
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.05)
                continue

            self._frame_count += 1
            if self._frame_count % FRAME_SKIP == 0:
                self._process(frame)

            annotated = self._draw_hud(frame)
            _, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
            with self._lock:
                self._frame_bytes = buf.tobytes()

    # ──────────────────────────────────────────
    #  Procesamiento de visión computacional
    # ──────────────────────────────────────────
    def _process(self, frame):
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result   = self._detector.detect(mp_image)

        if not result.face_landmarks:
            self._status.update({"face_detected": False, "eyes_closed": False,
                                  "ear": 0.0, "alert": False, "closed_time": 0.0})
            self._eyes_closed_since = None
            return

        lms = result.face_landmarks[0]   # lista de NormalizedLandmark

        ear_left  = eye_aspect_ratio(lms, LEFT_EYE,  w, h)
        ear_right = eye_aspect_ratio(lms, RIGHT_EYE, w, h)
        ear       = (ear_left + ear_right) / 2.0

        eyes_closed = ear < EAR_THRESHOLD

        # Cronómetro de ojos cerrados
        now = time.time()
        if eyes_closed:
            if self._eyes_closed_since is None:
                self._eyes_closed_since = now
            elapsed = now - self._eyes_closed_since
        else:
            self._eyes_closed_since = None
            elapsed = 0.0

        alert = elapsed >= CLOSED_SECONDS

        self._status = {
            "face_detected": True,
            "eyes_closed":   bool(eyes_closed),
            "ear":           float(round(ear, 3)),
            "alert":         bool(alert),
            "closed_time":   float(round(elapsed, 1)),
        }

    # ──────────────────────────────────────────
    #  HUD dibujado sobre el frame
    # ──────────────────────────────────────────
    def _draw_hud(self, frame):
        out = frame.copy()
        s   = self._status

        # Barra de EAR
        bar_x, bar_y = 10, 10
        cv2.rectangle(out, (bar_x, bar_y), (bar_x + 200, bar_y + 18),
                      (50, 50, 50), -1)
        fill = int(min(s["ear"] / 0.40, 1.0) * 200)
        color = (0, 200, 0) if not s["eyes_closed"] else (0, 80, 255)
        cv2.rectangle(out, (bar_x, bar_y), (bar_x + fill, bar_y + 18),
                      color, -1)
        cv2.putText(out, f"EAR: {s['ear']:.2f}", (bar_x + 4, bar_y + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

        # Etiqueta de estado
        label = "OJOS CERRADOS" if s["eyes_closed"] else "OJOS ABIERTOS"
        col   = (0, 80, 255)    if s["eyes_closed"] else (0, 200, 80)
        cv2.putText(out, label, (10, 52),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, col, 2)

        # Contador de tiempo
        if s["closed_time"] > 0:
            cv2.putText(out, f"Cerrados: {s['closed_time']}s",
                        (10, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (0, 120, 255), 1)

        # Overlay rojo de alerta
        if s["alert"]:
            overlay = out.copy()
            cv2.rectangle(overlay, (0, 0), (out.shape[1], out.shape[0]),
                          (0, 0, 200), -1)
            cv2.addWeighted(overlay, 0.25, out, 0.75, 0, out)
            cv2.putText(out, "¡DORMIDO!", (out.shape[1]//2 - 100, out.shape[0]//2),
                        cv2.FONT_HERSHEY_DUPLEX, 1.6, (0, 0, 255), 3)

        return out

    # ──────────────────────────────────────────
    #  API pública para Flask
    # ──────────────────────────────────────────
    def get_frame(self):
        with self._lock:
            return self._frame_bytes

    def get_status(self):
        return dict(self._status)

    def reset_alert(self):
        self._eyes_closed_since = None
        self._status["alert"]       = False
        self._status["closed_time"] = 0.0
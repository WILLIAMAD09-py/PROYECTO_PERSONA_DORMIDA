"""
app.py — Servidor Flask principal
Sistema de Detección de Sueño en Tiempo Real
"""

from flask import Flask, Response, render_template, jsonify
from detector import SleepDetector
import threading

app = Flask(__name__)

# Instancia única del detector (se comparte entre rutas)
detector = SleepDetector()
detector_thread = None


def gen_frames():
    """Generador de frames para el stream de video (MJPEG)."""
    while True:
        frame = detector.get_frame()
        if frame is None:
            continue
        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    """Endpoint que transmite el video en vivo al navegador."""
    return Response(gen_frames(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/status")
def status():
    """Endpoint JSON con el estado actual del detector."""
    return jsonify(detector.get_status())


@app.route("/reset")
def reset():
    """Reinicia la alerta manualmente."""
    detector.reset_alert()
    return jsonify({"ok": True})


if __name__ == "__main__":
    # Inicia la cámara en segundo plano antes de arrancar Flask
    cam_thread = threading.Thread(target=detector.start, daemon=True)
    cam_thread.start()

    print("  Abre tu navegador en  http://127.0.0.1:5000")
    app.run(debug=False, threaded=True)
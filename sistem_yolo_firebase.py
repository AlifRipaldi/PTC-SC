import os
import queue
import threading
import time
import uuid
from collections import deque

import cv2
import requests
from ultralytics import YOLO

# Isi melalui environment variable lokal di laptop. Jangan taruh sandi di GitHub.
API_KEY = os.getenv("FIREBASE_API_KEY", "AIzaSyBpcTNsb90f3P5NBvA_FA1kcahl6nbayg8")
EMAIL = os.getenv("FIREBASE_EMAIL", "device@sagatani.com")
PASSWORD = os.getenv("FIREBASE_PASSWORD", "SagaTani49")
DATABASE_URL = os.getenv("FIREBASE_DATABASE_URL", "https://sagatani-3091d-default-rtdb.asia-southeast1.firebasedatabase.app/").rstrip("/")
DEVICE_ID = os.getenv("DEVICE_ID", "R-001")
MODEL_PATH = os.getenv("YOLO_MODEL", "model/best.pt")
CAMERA_INDEX = int(os.getenv("YOLO_CAMERA_INDEX", "0"))
CONFIDENCE = float(os.getenv("YOLO_CONFIDENCE", "0.50"))

# Isi nama kelas jika model memiliki beberapa kelas, contoh: {"rat", "tikus"}.
# None berarti semua kelas model dianggap tikus (cocok untuk model satu kelas).
RAT_CLASSES = None
FRAMES_PER_CHECK = 5
MIN_POSITIVE_FRAMES = 2
CAMERA_EVENT_REFRESH_SECONDS = 5
REQUEST_POLL_SECONDS = 1.0
REQUEST_MAX_AGE_SECONDS = 20

if not all((API_KEY, EMAIL, PASSWORD, DATABASE_URL)):
    raise SystemExit(
        "Atur FIREBASE_API_KEY, FIREBASE_EMAIL, FIREBASE_PASSWORD, "
        "dan FIREBASE_DATABASE_URL sebelum menjalankan program."
    )

BASE = f"devices/{DEVICE_ID}/yolo"
AUTH_URL = "https://identitytoolkit.googleapis.com/v1/accounts:signInWithPassword"
REFRESH_URL = "https://securetoken.googleapis.com/v1/token"


class FirebaseRest:
    def __init__(self):
        self.lock = threading.Lock()
        self.id_token = ""
        self.refresh_token = ""
        self.expires_at = 0.0
        self.sign_in()

    def sign_in(self):
        response = requests.post(
            AUTH_URL,
            params={"key": API_KEY},
            json={"email": EMAIL, "password": PASSWORD, "returnSecureToken": True},
            timeout=10,
        )
        response.raise_for_status()
        data = response.json()
        with self.lock:
            self.id_token = data["idToken"]
            self.refresh_token = data["refreshToken"]
            self.expires_at = time.time() + int(data.get("expiresIn", "3600"))

    def token(self):
        with self.lock:
            refresh_needed = not self.id_token or time.time() >= self.expires_at - 120
            refresh_token = self.refresh_token
        if refresh_needed:
            response = requests.post(
                REFRESH_URL,
                params={"key": API_KEY},
                data={"grant_type": "refresh_token", "refresh_token": refresh_token},
                timeout=10,
            )
            response.raise_for_status()
            data = response.json()
            with self.lock:
                self.id_token = data["id_token"]
                self.refresh_token = data["refresh_token"]
                self.expires_at = time.time() + int(data.get("expires_in", "3600"))
        with self.lock:
            return self.id_token

    def request(self, method, path, body=None):
        url = f"{DATABASE_URL}/{path}.json"
        response = requests.request(
            method, url, params={"auth": self.token()}, json=body, timeout=8
        )
        if response.status_code == 401:
            self.sign_in()
            response = requests.request(
                method, url, params={"auth": self.token()}, json=body, timeout=8
            )
        response.raise_for_status()
        if response.content:
            return response.json()
        return None

    def get(self, path):
        return self.request("GET", path)

    def put(self, path, body):
        return self.request("PUT", path, body)


firebase = FirebaseRest()
model = YOLO(MODEL_PATH)
camera = cv2.VideoCapture(CAMERA_INDEX)
if not camera.isOpened():
    raise SystemExit(f"Webcam index {CAMERA_INDEX} tidak bisa dibuka.")

request_queue = queue.Queue()
stop_event = threading.Event()


def watch_requests():
    """Ambil permintaan ESP32 dari Firebase secara berkala di thread terpisah."""
    last_id = ""
    while not stop_event.is_set():
        try:
            req = firebase.get(f"{BASE}/request")
            if isinstance(req, dict):
                request_id = str(req.get("requestId", ""))
                if req.get("status") == "pending" and request_id and request_id != last_id:
                    request_queue.put((request_id, time.monotonic()))
                    last_id = request_id
        except requests.RequestException as exc:
            print(f"[Firebase] gagal membaca permintaan: {exc}")
        stop_event.wait(REQUEST_POLL_SECONDS)


def rat_confidences(result):
    found = []
    for box in result.boxes:
        class_name = str(result.names[int(box.cls[0])]).strip().lower()
        if RAT_CLASSES is None or class_name in RAT_CLASSES:
            found.append(float(box.conf[0]))
    return found


thread = threading.Thread(target=watch_requests, daemon=True)
thread.start()

print(f"YOLO aktif | device={DEVICE_ID} | model={MODEL_PATH} | kamera={CAMERA_INDEX}")
print("Deteksi kamera dikirim mandiri ke Firebase; Ctrl+C untuk berhenti.")

recent_frames = deque(maxlen=FRAMES_PER_CHECK)
pending_requests = []
positive_streak = 0
last_camera_event_time = 0.0
frame_number = 0
last_firebase_error = 0.0

try:
    while True:
        ok, frame = camera.read()
        if not ok:
            print("Frame webcam gagal dibaca; mencoba kembali.")
            time.sleep(0.2)
            continue

        result = model.predict(frame, conf=CONFIDENCE, verbose=False)[0]
        confidences = rat_confidences(result)
        detected = bool(confidences)
        best_confidence = max(confidences, default=0.0)
        frame_number += 1
        recent_frames.append((frame_number, detected, best_confidence))

        if detected:
            positive_streak += 1
        else:
            positive_streak = 0

        # Kirim satu event saat kamera mulai melihat tikus, bukan setiap frame.
        now_monotonic = time.monotonic()
        if (positive_streak >= 2 and
                now_monotonic - last_camera_event_time >= CAMERA_EVENT_REFRESH_SECONDS):
            event = {
                "eventId": uuid.uuid4().hex,
                "detected": True,
                "confidence": best_confidence,
                "source": "webcam_yolo",
                "updatedAt": {".sv": "timestamp"},
            }
            try:
                firebase.put(f"{BASE}/cameraEvent", event)
                last_camera_event_time = now_monotonic
                print(f"[KAMERA] tikus terdeteksi (confidence {best_confidence:.2f}); event Firebase dikirim")
            except requests.RequestException as exc:
                print(f"[Firebase] gagal mengirim deteksi kamera: {exc}")

        while True:
            try:
                request_id, received_at = request_queue.get_nowait()
                pending_requests.append({"id": request_id, "start": frame_number,
                                         "received": received_at})
                print(f"[PIR] permintaan konfirmasi diterima: {request_id}")
            except queue.Empty:
                break

        still_pending = []
        for item in pending_requests:
            age = time.monotonic() - item["received"]
            if age > REQUEST_MAX_AGE_SECONDS:
                print(f"[PIR] permintaan kedaluwarsa: {item['id']}")
                continue

            window = [sample for sample in recent_frames
                      if item["start"] <= sample[0] < item["start"] + FRAMES_PER_CHECK]
            if frame_number < item["start"] + FRAMES_PER_CHECK - 1:
                still_pending.append(item)
                continue

            positives = [sample for sample in window if sample[1]]
            confirmed = len(positives) >= MIN_POSITIVE_FRAMES
            confidence = max((sample[2] for sample in positives), default=0.0)
            result_body = {
                "requestId": item["id"],
                "detected": confirmed,
                "confidence": confidence,
                "processedAt": {".sv": "timestamp"},
            }
            try:
                firebase.put(f"{BASE}/result", result_body)
                status = "TIKUS TERKONFIRMASI" if confirmed else "TIDAK ADA TIKUS"
                print(f"[PIR] {status} ({len(positives)}/{FRAMES_PER_CHECK}, {confidence:.2f}) -> hasil dikirim")
            except requests.RequestException as exc:
                print(f"[Firebase] gagal mengirim hasil PIR: {exc}")

        pending_requests = still_pending

        # Tampilan kamera membantu pengguna mengatur posisi webcam dan ambang deteksi.
        view = result.plot()
        cv2.putText(view, f"tikus={int(detected)} conf={best_confidence:.2f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow("YOLO - monitoring tikus", view)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
except KeyboardInterrupt:
    print("YOLO dihentikan.")
finally:
    stop_event.set()
    camera.release()
    cv2.destroyAllWindows()

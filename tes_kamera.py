import time
import cv2
from ultralytics import YOLO

AMBANG = 0.25
NOMOR_KAMERA = 1      # kalau layar hitam atau error, coba 1

model = YOLO("model/best.pt")
kamera = cv2.VideoCapture(NOMOR_KAMERA)

if not kamera.isOpened():
    raise SystemExit("Kamera tidak bisa dibuka. Coba ganti NOMOR_KAMERA ke 1.")

print("Tekan q pada jendela video untuk berhenti.")
while True:
    ok, frame = kamera.read()
    if not ok:
        break
    t0 = time.time()
    hasil = model.predict(frame, conf=AMBANG, verbose=False)[0]
    ms = (time.time() - t0) * 1000
    tampil = hasil.plot()
    cv2.putText(tampil, f"{ms:.0f} ms | tikus: {len(hasil.boxes)}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.imshow("Tes tikus", tampil)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

kamera.release()
cv2.destroyAllWindows()
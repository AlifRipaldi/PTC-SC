import csv
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import serial
from ultralytics import YOLO

PORT = "COM3"          # ganti sesuai port ESP32 (lihat Device Manager)
BAUD = 115200
NOMOR_KAMERA = 0
AMBANG = 0.5           # confidence minimal untuk dianggap tikus
JUMLAH_FOTO = 3        # berapa foto diambil setiap PIR terpicu
BUTUH = 2              # minimal berapa foto harus berisi tikus

# Opsional: isi nama kelas tikus pada modelmu, misalnya {"rat", "tikus"}.
# None = semua kelas yang terdeteksi dianggap tikus (cocok bila model hanya 1 kelas).
KELAS_TIKUS = None

# Nama skenario untuk catatan CSV. Isi lewat perintah, contoh:
#   py laptop_yolo_repel.py foto_tikus
#   py laptop_yolo_repel.py kucing
SKENARIO = sys.argv[1] if len(sys.argv) > 1 else "uji"
LOG_CSV = Path("log/keputusan.csv")

Path("log").mkdir(exist_ok=True)
model = YOLO("model/best.pt")


def catat(jumlah, conf, keputusan):
    """Simpan satu baris hasil keputusan ke log/keputusan.csv (bisa dibuka di Excel)."""
    try:
        baru = not LOG_CSV.exists()
        with LOG_CSV.open("a", newline="") as f:
            w = csv.writer(f)
            if baru:
                w.writerow(["waktu", "skenario", f"tikus_dari_{JUMLAH_FOTO}",
                            "conf_terbaik", "keputusan"])
            w.writerow([datetime.now().isoformat(timespec="seconds"), SKENARIO,
                        jumlah, f"{conf:.2f}", keputusan])
    except OSError as e:
        # Biasanya karena file CSV sedang terbuka di Excel. Jangan ganggu alur serial.
        print(f"  [CSV] gagal menyimpan ({e}). Tutup file CSV jika sedang dibuka di Excel.")


def buka_port():
    s = serial.Serial(PORT, BAUD, timeout=1)
    time.sleep(2)              # ESP32 biasanya reset saat port dibuka
    s.reset_input_buffer()
    return s


# Sambung ulang otomatis bila kabel lepas atau ESP32 reset
def sambung_ulang(lama):
    try:
        lama.close()
    except Exception:
        pass
    while True:
        print(f"[SERIAL] terputus, mencoba menyambung ke {PORT}...")
        time.sleep(3)
        try:
            s = buka_port()
            print("[SERIAL] tersambung kembali. "
                  "ESP32 mungkin perlu ~50 detik (WiFi + pemanasan PIR) sebelum siap.")
            return s
        except serial.SerialException:
            continue


try:
    esp = buka_port()
except serial.SerialException as e:
    raise SystemExit(f"Port {PORT} tidak bisa dibuka: {e}\n"
                     "Tutup Serial Monitor Arduino dan cek nomor port.")

kamera = cv2.VideoCapture(NOMOR_KAMERA)
if not kamera.isOpened():
    raise SystemExit("Kamera tidak bisa dibuka. Coba ganti NOMOR_KAMERA.")


def confidence_tikus(r):
    """Daftar confidence untuk kotak yang dianggap tikus pada satu hasil prediksi."""
    hasil = []
    for kotak in r.boxes:
        nama = r.names[int(kotak.cls[0])].lower()
        if KELAS_TIKUS is None or nama in KELAS_TIKUS:
            hasil.append(float(kotak.conf[0]))
    return hasil


print(f"Skenario: {SKENARIO} | catatan: {LOG_CSV}")
print("Berjalan. Menunggu PIR (ESP32 butuh WiFi + ~30 detik pemanasan PIR).")
print("Tekan Ctrl + C untuk berhenti.")

try:
    while True:
        try:
            baris = esp.readline().decode(errors="ignore").strip()
        except (serial.SerialException, OSError):
            esp = sambung_ulang(esp)
            continue

        if not baris:
            continue

        if baris != "GERAK":
            # Tampilkan log ESP32 ([PUTAR], [EVALUASI], status WiFi/Firebase, dll.)
            if not baris.startswith("PIR:"):
                print("  [ESP32]", baris)
            continue

        print(datetime.now().strftime("%H:%M:%S"), "PIR terpicu, memeriksa kamera...")

        for _ in range(5):            # buang frame lama di buffer kamera
            kamera.read()

        jumlah_tikus, terbaik = 0, 0.0
        for i in range(JUMLAH_FOTO):
            ok, frame = kamera.read()
            if not ok:
                continue
            r = model.predict(frame, conf=AMBANG, verbose=False)[0]
            conf_list = confidence_tikus(r)
            if conf_list:
                jumlah_tikus += 1
                terbaik = max(terbaik, max(conf_list))
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            cv2.imwrite(f"log/{stamp}_{i}.jpg", r.plot())
            time.sleep(0.3)

        # Kirim dulu ke ESP32, lalu catat hasil yang sebenarnya terjadi.
        keputusan = "REPEL" if jumlah_tikus >= BUTUH else "diabaikan"
        try:
            esp.reset_input_buffer()   # buang pesan GERAK yang menumpuk selama pemeriksaan
            if keputusan == "REPEL":
                esp.write(b"REPEL\n")  # ESP32 lalu menjalankan Fuzzy + MAB
        except (serial.SerialException, OSError):
            keputusan = "GAGAL_KIRIM"
            esp = sambung_ulang(esp)

        catat(jumlah_tikus, terbaik, keputusan)   # aman: error CSV tidak mengganggu serial

        if keputusan == "REPEL":
            print(f"  TIKUS ({jumlah_tikus}/{JUMLAH_FOTO}, conf {terbaik:.2f}) -> REPEL dikirim")
        elif keputusan == "diabaikan":
            print(f"  Bukan tikus ({jumlah_tikus}/{JUMLAH_FOTO}) -> diabaikan")
        else:
            print(f"  TIKUS ({jumlah_tikus}/{JUMLAH_FOTO}) tetapi REPEL gagal dikirim: port terputus.")
except KeyboardInterrupt:
    print("Dihentikan.")
finally:
    kamera.release()
    try:
        esp.close()
    except Exception:
        pass
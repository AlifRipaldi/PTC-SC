"""
Ukur seberapa jauh model masih bisa mengenali tikus (confidence vs jarak).

Cara pakai:
    py tes_jarak.py
    py tes_jarak.py --model model/best.pt --jarak 30cm,60cm,100cm --conf 0.25
    py tes_jarak.py --width 1280 --height 720 --imgsz 640     (coba resolusi kamera lebih tinggi)

Pegang foto tikus di HP (atau tikus mainan) di depan webcam.
Tombol di jendela video:
    1 2 3 ...  pilih label jarak (sesuai urutan --jarak), lalu tahan posisi sekitar 10-15 detik
    i          ganti imgsz antara nilai --imgsz dan 960 (untuk membandingkan)
    q          berhenti dan tampilkan rekap

Tahan HP setenang mungkin di tiap jarak. Rekap tersimpan di hasil_tes_jarak.csv.
"""
import argparse
import csv
import statistics
import time
from collections import defaultdict

import cv2


class Rekap:
    def __init__(self):
        self.data = defaultdict(lambda: {"frame": 0, "deteksi": 0, "conf": [], "rasio": []})

    def catat(self, jarak, imgsz, conf=None, rasio=None):
        s = self.data[(jarak, imgsz)]
        s["frame"] += 1
        if conf is not None:
            s["deteksi"] += 1
            s["conf"].append(conf)
            s["rasio"].append(rasio)

    def baris(self):
        hasil = []
        for (jarak, imgsz), s in self.data.items():   # urutan = urutan pertama kali dicatat
            n, d = s["frame"], s["deteksi"]
            hasil.append({
                "jarak": jarak,
                "imgsz": imgsz,
                "frame": n,
                "terdeteksi_%": round(100.0 * d / n, 1) if n else 0.0,
                "conf_median": round(statistics.median(s["conf"]), 2) if d else "",
                "conf_maks": round(max(s["conf"]), 2) if d else "",
                "kotak_median_%frame": round(100.0 * statistics.median(s["rasio"]), 1) if d else "",
            })
        return hasil


def cetak_rekap(rekap, path_csv):
    baris = rekap.baris()
    if not baris:
        print("Belum ada data.")
        return
    kolom = list(baris[0].keys())
    print("\nREKAP")
    print(" | ".join(f"{k:>18s}" for k in kolom))
    for b in baris:
        print(" | ".join(f"{str(b[k]):>18s}" for k in kolom))
    with open(path_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=kolom)
        w.writeheader()
        w.writerows(baris)
    print(f"\nTersimpan: {path_csv}")


def main():
    ap = argparse.ArgumentParser(description="Tes confidence tikus vs jarak.")
    ap.add_argument("--model", default="model/best.pt")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--conf", type=float, default=0.25, help="ambang rendah supaya terlihat angka sebenarnya")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--width", type=int, default=0)
    ap.add_argument("--height", type=int, default=0)
    ap.add_argument("--jarak", default="30cm,60cm,100cm", help="label jarak dipisah koma (tombol 1,2,3,...)")
    ap.add_argument("--out", default="hasil_tes_jarak.csv")
    args = ap.parse_args()

    from ultralytics import YOLO   # diimpor di sini agar Rekap bisa diuji tanpa ultralytics

    labels = [x.strip() for x in args.jarak.split(",") if x.strip()][:9]
    ukuran = [args.imgsz] if args.imgsz == 960 else [args.imgsz, 960]
    idx_ukuran, idx_jarak = 0, 0

    model = YOLO(args.model)
    cam = cv2.VideoCapture(args.camera)
    if not cam.isOpened():
        raise SystemExit("Kamera tidak bisa dibuka. Coba --camera 1")
    if args.width and args.height:
        cam.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cam.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    print(f"Resolusi kamera: {int(cam.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cam.get(cv2.CAP_PROP_FRAME_HEIGHT))}")
    print(f"Jarak: {labels}. Tombol 1-{len(labels)} untuk memilih, i ganti imgsz, q berhenti.")

    rekap = Rekap()
    try:
        while True:
            ok, frame = cam.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            imgsz = ukuran[idx_ukuran]
            t0 = time.time()
            r = model.predict(frame, conf=args.conf, imgsz=imgsz, verbose=False)[0]
            ms = (time.time() - t0) * 1000

            conf = rasio = None
            if len(r.boxes):
                i = int(r.boxes.conf.argmax())
                conf = float(r.boxes.conf[i])
                x1, y1, x2, y2 = r.boxes.xyxy[i].tolist()
                rasio = (x2 - x1) * (y2 - y1) / float(w * h)
            jarak = labels[idx_jarak]
            rekap.catat(jarak, imgsz, conf, rasio)

            view = r.plot()
            teks1 = f"jarak: {jarak} | imgsz {imgsz} | {ms:.0f} ms"
            teks2 = (f"tikus terbaik: {conf:.2f} | kotak {rasio:.1%} frame"
                     if conf is not None else "tidak terdeteksi")
            cv2.putText(view, teks1, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(view, teks2, (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow("Tes jarak", view)

            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
            if k == ord("i"):
                idx_ukuran = (idx_ukuran + 1) % len(ukuran)
            elif ord("1") <= k <= ord("9") and (k - ord("1")) < len(labels):
                idx_jarak = k - ord("1")
    except KeyboardInterrupt:
        pass
    finally:
        cam.release()
        cv2.destroyAllWindows()
        cetak_rekap(rekap, args.out)


if __name__ == "__main__":
    main()

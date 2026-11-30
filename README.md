# YOLO Webcam + Firebase

Program ini berjalan di laptop yang terhubung ke webcam. ESP32 boleh hanya diberi daya dan terhubung ke Wi-Fi; laptop dan ESP32 bertukar data melalui Firebase Realtime Database.

## Jalur Firebase

- ESP32 mengirim permintaan PIR ke `devices/{DEVICE_ID}/yolo/request` dengan `status: pending`.
- Program laptop membaca permintaan itu, memeriksa lima frame, lalu menulis hasil ke `devices/{DEVICE_ID}/yolo/result`.
- Program laptop juga terus mendeteksi kamera. Saat tikus mulai terdeteksi, event mandiri dikirim ke `devices/{DEVICE_ID}/yolo/cameraEvent`.
- ESP32 hanya memutar suara otomatis jika kondisi gelap dan event deteksi kamera masih baru. Deteksi kamera mandiri tidak memerlukan PIR.

## Persiapan satu kali

1. Pastikan file model tersedia di `model/best.pt`.
2. Buka PowerShell pada folder proyek ini.
3. Pasang kebutuhan program: `py -m pip install -r requirements.txt`.
4. Isi variabel lokal berikut dengan API key Firebase Web, akun email/password Firebase yang diizinkan oleh aturan database, URL RTDB, dan ID perangkat. Jangan masukkan sandi ke file Python atau unggah ke GitHub.

```powershell
$env:FIREBASE_API_KEY = "API_KEY_FIREBASE"
$env:FIREBASE_EMAIL = "EMAIL_AKUN_FIREBASE"
$env:FIREBASE_PASSWORD = "PASSWORD_AKUN_FIREBASE"
$env:FIREBASE_DATABASE_URL = "https://nama-database.firebasedatabase.app"
$env:DEVICE_ID = "R-001"
```

Jalankan YOLO dari folder proyek supaya lokasi model ditemukan:

```powershell
py sistem_yolo_firebase.py
```

Tekan `q` di jendela kamera atau `Ctrl+C` di terminal untuk berhenti. Jika webcam lain yang harus dipakai, atur `$env:YOLO_CAMERA_INDEX = "1"` sebelum menjalankan.

## Catatan

- ESP32 dan laptop harus memakai project Firebase dan `DEVICE_ID` yang sama.
- Akun yang dipakai laptop perlu izin baca/tulis pada jalur `devices/{DEVICE_ID}/yolo` sesuai Firebase Database Rules. Firebase Rules tetap harus membatasi akses ke akun/perangkat yang sesuai.
- Program memakai login Firebase email/password, bukan service-account admin. Jangan pernah mengirimkan password atau file rahasia lewat chat.
- `data.yaml` hanya diperlukan untuk melatih model. Untuk menjalankan inferensi, program memakai `model/best.pt`.
- Jika model memiliki beberapa kelas, atur `RAT_CLASSES` di file Python agar hanya label tikus yang memicu alat.
- File lama `sistem_pir.py` menggunakan kabel serial dan alur lama. Jalankan `sistem_yolo_firebase.py` untuk alur Firebase ini. Tutup Serial Monitor ketika melakukan upload firmware ESP32.

## Drowsy Driver Detection (CNN-Rules + Face Detection)

Sistem deteksi kantuk yang menggabungkan deteksi wajah menggunakan OpenCV dan analisis citra wajah menggunakan model CNN.  Aplikasi ini mendeteksi kondisi mengantuk (drowsy) atau tidak (not_drowsy) berdasarkan gambar crop wajah secara real-time, serta dilengkapi fitur deteksi menguap (yawn), anggukan kepala (head nod), alarm otomatis, pencatatan peristiwa, dan tampilan visual statistik tingkat kantuk.

Fitur aplikasi:
1. **Deteksi Kantuk Utama (berbasis Analisis Wajah oleh AI) 🧠**  
   Detektor inti menggunakan model deep learning (CNN).  
   - Jika skor kantuk > 0.85 dan bertahan selama 1.2 detik, status berubah menjadi **MENGANTUK**.
   - Alarm baru akan mati jika skor kantuk < 0.60 (mencegah alarm berbunyi-mati terus menerus).

2. **Deteksi Menguap (Yawn Detection)**  
   Sistem mengukur seberapa lebar mulut terbuka.  
   - Jika rasio bukaan mulut (MAR) > 0.6 selama 20 frame (~0.7 detik), dianggap **MENGUAP** dan memicu peringatan.

3. **Deteksi Anggukan Kepala (Head Nod Detection)**  
   Melacak posisi kepala secara 3D untuk mendeteksi anggukan tiba-tiba.  
   - Jika sudut kepala menunduk < -10 derajat selama 5 frame (sangat cepat), dianggap **ANGGUKAN KANTUK** dan memicu peringatan.

4. **Sistem Peringatan Multi-Sinyal**  
   Menggabungkan ketiga detektor di atas.  
   - Alarm berbunyi jika **salah satu** dari 3 kondisi terpenuhi (skor CNN, menguap, atau anggukan).

5. **Tampilan Visual & Antarmuka Lengkap (Real-time Feedback)**  
   - Live Video: Tampilan langsung dari webcam.
   - Jaring Wajah: Facial landmarks dari MediaPipe.
   - Teks Status: Angka real-time untuk CNN Prob, MAR, dan Pitch kepala.
   - Grafik Statistik: Kurva biru tren tingkat kantuk, garis batas merah (ON) dan kuning (OFF).
   - Peringatan Visual: Teks besar "BAHAYA MENGANTUK!" saat alarm aktif.

6. **Pencatatan Peristiwa Otomatis (Event Logging)**  
   - Setiap alarm berbunyi, aplikasi mencatat ke file `drowsiness_log.csv`.
   - Catatan berisi waktu kejadian, jenis pemicu (CNN, menguap, anggukan), dan nilai skornya.


## Struktur Proyek

```
.
├─ assets/
│  └─ alarm.wav                # File alarm audio (opsional, bisa diganti)
├─ data/
│  ├─ raw/
│  │  ├─ drowsy/               # Gambar kelas 'drowsy'
│  │  └─ not_drowsy/           # Gambar kelas 'not_drowsy'
│  ├─ processed/               # Output pra-pemrosesan (opsional)
│  └─ test/                    # Dataset uji (test set, hasil crop wajah)
├─ models/
│  └─ drowsiness_model.h5      # Model terlatih
├─ src/
│  ├─ crop_dataset.py          # Crop wajah dari gambar full frame
│  ├─ evaluate.py              # Evaluasi model (classification report & confusion matrix)
│  ├─ main.py                  # Deteksi real-time dari webcam
│  ├─ model.py                 # Arsitektur CNN
│  ├─ train.py                 # Skrip pelatihan model
│  └─ utils.py                 # Utilitas loading & pra-pemrosesan data
├─ requirements.txt            # Daftar dependensi
├─ training_history.csv        # Log training (opsional)
├─ classification_report.csv   # Hasil evaluasi metrik
├─ confusion_matrix.csv        # Hasil evaluasi confusion matrix
├─ confusion_matrix_plot.png   # Visualisasi confusion matrix
└─ training_history.png        # Grafik training/validasi
```


## Instalasi (Windows, cmd.exe)

1) Buat dan aktifkan virtualenv (opsional tapi disarankan):

```
python -m venv .venv
.venv\Scripts\activate
```

2) Pasang dependensi:

```
pip install --upgrade pip
pip install -r requirements.txt
```


## Persyaratan

- Python 3.9–3.11 direkomendasikan
- Sistem operasi: Windows (uji pada Windows 10/11)


## Instalasi Dependensi

Jalankan perintah berikut di Command Prompt (cmd.exe):

```
python -m venv .venv
.venv\Scripts\activate
pip install --upgrade pip
pip install tensorflow opencv-python numpy scikit-learn playsound
```

Catatan:
- Jika ada kendala instalasi TensorFlow, cek versi Python yang didukung dan Visual C++ Redistributable.


## Menyiapkan Dataset
1. Link Dataset untuk training dan validation:
https://www.kaggle.com/datasets/rakibuleceruet/drowsiness-prediction-dataset

2. Link Dataset untuk testing:
https://www.kaggle.com/code/esraameslamsayed/driver-drowsiness-detection-cnn-mobilenetv2/input

Letakkan gambar pada struktur berikut:

```
data\raw\drowsy\        # gambar kelas drowsy
data\raw\not_drowsy\    # gambar kelas not_drowsy
```
Jalankan crop_dataset.py:
```
python src\crop_dataset.py
```

Format yang didukung: .jpg, .jpeg, .png, .bmp. Ukuran gambar akan diubah menjadi 224x224 piksel secara otomatis.


## Melatih Model

Jalankan dari root proyek:

```
python src\train.py
```

Yang dilakukan skrip:
- Membaca gambar dari folder `data/processed` dan membaginya menjadi train dan validation (80%/20%).
- Melakukan preprocessing: resize ke 224x224 piksel dan normalisasi piksel ke [0,1].
- Melatih model CNN menggunakan optimizer Adam dan loss binary_crossentropy.
- Menyimpan model terbaik ke `models/drowsiness_model.h5` berdasarkan nilai loss validasi.
- Menampilkan metrik per-epoch: loss dan accuracy untuk training dan validation.
- Menyimpan histori training ke file `training_history.csv` dan grafik ke `training_history.png`.

## Evaluasi Model

1. **Siapkan data test di `data/test/drowsy/` dan `data/test/not_drowsy/` (crop wajah).**
2. Jalankan evaluasi:
   ```
   python src/evaluate.py
   ```
3. Hasil evaluasi:
   - Classification report: `classification_report.csv`
   - Confusion matrix: `confusion_matrix.csv`
   - Grafik confusion matrix: `confusion_matrix_plot.png`

**Contoh output evaluasi:**
- Akurasi test: 88%
- Precision, recall, f1-score per kelas
- Confusion matrix visual


## Menjalankan Deteksi Real-time

Pastikan `assets\alarm.wav` adalah file audio .wav yang valid. Lalu jalankan:

```
.venv\Scripts\activate
python src\main.py
```

Kontrol:
- Tekan `q` untuk keluar.


## Catatan Penting

- Audio alarm diputar non-blokir (thread terpisah) agar tampilan video tetap lancar.
- Ambang drowsy default: 0.7; jumlah frame berturut-turut: 20. Ubah sesuai kebutuhan di `src/main.py`.
- Pipeline pra-pemrosesan saat inferensi menyamakan dengan saat pelatihan (ubah ukuran 224x224 dan normalisasi /255.0).



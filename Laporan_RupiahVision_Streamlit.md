# Laporan RupiahVision: Migrasi ke Streamlit

**Tanggal:** 29 Desember 2026  
**Platform:** Windows 10/Python 3.12.10/Streamlit 1.69.0  
**Arsitektur:** Satu stack Python (tanpa Node.js, tanpa Docker)

---

## BAB IV — Modeling

### 4.1 Tujuan
Membangun model klasifikasi nominal uang rupiah menggunakan transfer learning MobileNetV2 yang dapat mengidentifikasi 7 kelas uang: `100k`, `50k`, `20k`, `10k`, `5k`, `2k`, `1k`.

### 4.2 Arsitektur Model
- **Base Model:** MobileNetV2 (pre-trained pada ImageNet)
- **Transfer Learning:** Fine-tuning sebagian layer terakhir, bebas kanvas (top) dilapisi dengan:
  - GlobalAveragePooling2D
  - Dropout (rate=0.5)
  - Dense layer (256 units, activation=relu)
  - Dense output layer (7 units, activation=softmax)
- **Preprocessing:** `Rescaling(1/127.5, offset=-1)` sudah *bake* di dalam `model_v2.keras`
- **Optimizer:** SGD dengan learning rate awal=0.01, diminuyendo menggunakan ReduceLROnPlateau
- **Regularisasi:** L2 regularization + Dropout

### 4.3 Hasil Evaluasi Latihan
| Metrik | Nilai |
|---|---|
| Akurasi validasi | **98,99%** |
| Loss validasi | **0,0797** |
| Weighted average F1-score | **98,99%** |
| Macro average F1-score | **98,81%** |
| Kelas terbaik | `2k` (100%) |
| Kelas terburuk | `20k` (97,87%) |

*Dipvalidasi pada 493 citra dengan stratified split 1.972 train / 493 val (seed 42).*

### 4.4 Dataset
- **Total gambar:** 2.465 gambar per kelas
- **Klas distribusi:** `100k` (227), `10k` (471), `1k` (484), `20k` (271), `2k` (372), `50k` (171), `5k` (469)
- **Duplikasi ditemukan:** 150 pasangan nama dasar sama, 137 kelompok file identik (279 file)
- **Kelas terkecil:** `50k` (171 gambar validasi)

---

## BAB V — Evaluation

### 5.1 Evaluasi Latihan (Training Evaluation)
*Lihat Bab IV poin 4.3 untuk metrik lengkap.*

### 5.2 Uji Dunia Nyata pada Aplikasi Streamlit
Pengujian dilakukan pada 29 Desember 2026 menggunakan 14 citra uji (2 citra per kelas). Setiap citra diprediksi melalui fungsi `predict_image` di `streamlit_app.py` setelah model dimuat dan satu kali pemanasan (*warm-up*).

**Tabel 5.3 Hasil Uji Inferensi Melalui Aplikasi Streamlit**

| No | Aktual | Nama File | Prediksi | Confidence | Waktu Inferensi (ms) | Status |
|---:|---|---|---|---:|---:|---|
| 1 | 100k | `UANG RUPOAH 100K  (1).jpeg` | 100k | 100,00% | 1.273,1 | Benar |
| 2 | 100k | `UANG RUPOAH 100K  (200).jpeg` | 100k | 98,42% | 1.251,6 | Benar |
| 3 | 10k | `003229DA-E6B4-48E1-A10C-8173D790B144.jpg` | 10k | 100,00% | 1.289,0 | Benar |
| 4 | 10k | `IMG_20261227_150407.jpg` | 10k | 99,98% | 1.467,0 | Benar |
| 5 | 1k | `09BFF72C-18E5-4707-89E0-650F2CA898BF.jpg` | 1k | 100,00% | 1.500,9 | Benar |
| 6 | 1k | `WhatsApp Image 2023-03-04 at 22.02.04 (2).jpeg` | 1k | 100,00% | 1.283,6 | Benar |
| 7 | 20k | `20261227_144109.jpg` | 20k | 100,00% | 1.992,0 | Benar |
| 8 | 20k | `UANG RUPIAH 20K  (17).jpeg` | 20k | 100,00% | 1.358,1 | Benar |
| 9 | 2k | `IMG20261225231835.jpg` | 2k | 100,00% | 1.471,9 | Benar |
| 10 | 2k | `IMG20261226000454.jpg` | 2k | 100,00% | 1.453,8 | Benar |
| 11 | 50k | `UANG RUPIAH 50K (1).jpeg` | 50k | 100,00% | 1.286,4 | Benar |
| 12 | 50k | `UANG RUPIAH 50K (21).jpeg` | 50k | 99,29% | 1.328,6 | Benar |
| 13 | 5k | `IMG20261227125927.jpg` | 5k | 100,00% | 1.395,0 | Benar |
| 14 | 5k | `IMG20261227132155.jpg` | 5k | 100,00% | 1.414,2 | Benar |

**Ringkasan hasil pengujian:**

- **Akurasi uji:** **14 dari 14 citra benar**, atau **100%**.
- **Rata-rata confidence:** **99,84%** untuk seluruh 14 prediksi. Sebanyak 11 dari 14 prediksi memiliki confidence 100,00%; nilai terendah adalah 98,42% pada citra `UANG RUPOAH 100K  (200).jpeg`.
- **Waktu inferensi:** rata-rata **1.411,8 ms** (sekitar 1,4 detik), tercepat 1.251,6 ms, terlama 1.992,0 ms. Waktu mencakup pembacaan berkas menjadi gambar, rotasi EXIF, konversi RGB, *resize* 224 × 224 dengan interpolasi bilinear, konversi ke `float32`, dan inferensi model di CPU. Waktu muat model pertama kali (sekitar 7 detik) dan latensi antarmuka Streamlit tidak termasuk.

**Perbandingan praproses (versus versi lama):**
Pada pengujian versi sebelumnya, citra `UANG RUPOAH 100K  (200).jpeg` yang terbalik, miring, dan terlipat diprediksi sebagai `20k` dengan confidence 85,64%. Pada pipeline Streamlit, citra yang sama dikenali sebagai `100k` dengan confidence 98,42%. Perbedaan ini terkait perubahan praproses: versi lama memakai Sharp dengan mode `fit: contain` dan latar putih sebelum *worker* Pillow melakukan *resize*, sedangkan versi Streamlit langsung melakukan *resize* 224 × 224 dengan interpolasi bilinear sebagaimana pipeline pelatihan `image_dataset_from_directory`. Satu citra tidak cukup untuk menyimpulkan perbaikan secara umum.

**Pengujian fungsional aplikasi Streamlit:**

- **Halaman utama dan kesehatan server:** `GET /` dan `GET /_stcore/health` mengembalikan HTTP 200; halaman memuat panel **SCANNER UANG**, panel **HASIL PEMERIKSAAN**, pengunggah berkas, dan tombol **SCAN SEKARANG** dalam keadaan nonaktif sebelum gambar valid dipilih.
- **Unggah dan pratinjau:** Berhasil unggah `UANG RUPOAH 100K  (1).jpeg`, pratinjau tampil, tombol **SCAN SEKARANG** aktif.
- **Prediksi 100k:** Menampilkan **Rp 100.000**, perkiraan **≈ $5.42**, catatan kurs **Perkiraan kurs: Rp 18.439 = $1**, confidence **100,00%**, badge **Hasil cukup yakin**.
- **Prediksi 2k dan riwayat:** Unggahan kedua menghasilkan **Rp 2.000** dan **≈ $0.11**. Riwayat menampilkan dua entri terbaru. Tombol **Hapus** mengosongkan riwayat, hasil prediksi terakhir tetap ditampilkan.
- **Probabilitas kelas:** Panel *Lihat probabilitas tiap kelas* menampilkan tujuh baris probabilitas (satu per nominal), terurut dari terbesar. Untuk hasil 2k, kelas 2k bernilai 100,00% dan enam kelas lain 0,00%.
- **Berkas gambar tidak valid:** Berkas `broken.jpg` (teks) ditolak dengan pesan `"Gambar tidak dapat dibaca. Pastikan file adalah gambar JPG, PNG, atau WebP yang valid."` dan tombol scan nonaktif. Setelah berkas valid diunggah, pesan hilang dan tombol scan aktif kembali.
- **Pembatasan format dan ukuran:** Pengunggah hanya menerima JPG, JPEG, PNG, WebP; `.streamlit/config.toml` menetapkan `maxUploadSize = 10` (10 MB).
- **Kurs USD:** Live dari `open.er-api.com` menghasilkan `18438,856165` IDR per USD. Kegagalan pengambilan menggunakan kurs fallback `18400` dengan status `cached` dan percobaan ulang setiap 5 menit. Tanpa kamera: antarmuka hanya memuat pengunggah berkas; tidak ada elemen kamera, `<video>`, atau tombol pengambilan gambar.
- **Konsol peramban:** Pengujian otomatis alur unggah, scan, buka probabilitas, dan hapus riwayat tidak menghasilkan kesalahan JavaScript di konsol.

**Keterbatasan uji dunia nyata:**
Meskipun pengujian dilakukan melalui aplikasi yang berjalan dan antarmukanya diuji otomatis, seluruh 14 citra uji berasal dari dataset yang sama dan sebagian besar berlatar belakang seragam. Capaian 100% pada 14 citra tidak dapat dibandingkan langsung dengan akurasi validasi 98,99% dan belum mewakili performa pada kondisi lapangan yang sebenarnya karena sampelnya kecil, tidak independen, dan model telah dipilih sebelumnya. Variasi kualitas foto nyata—seperti orientasi terbalik, lipatan, bayangan, dan pencahayaan—tetap perlu diuji pada sampel yang lebih besar dan beragam.

---

## BAB VI — Deployment

### 6.1 Tujuan Deployment
Membawakan model klasifikasi nominal uang rupiah ke pengguna akhir melalui aplikasi web yang diakses melalui penjelajah (*browser*), tanpa mengharuskan pengguna memasang Python, TensorFlow, atau pustaka lain secara langsung.

**Tujuan spesifik:**

1. **Menyediakan antarmuka pengguna yang sederhana.** Pengguna cukup mengunggah citra uang rupiah lalu menekan tombol scan untuk memperoleh hasil nominal.
2. **Menyatuni antarmuka dan inferensi dalam satu aplikasi Python.** Model `model_v2.keras` dijalankan langsung di dalam proses server Streamlit, sehingga tidak lagi diperlukan server Node.js, berkas HTML/JavaScript terpisah, maupun proses *worker* inferensi.
3. **Melakukan praproses yang konsisten dengan pelatihan.** Citra yang diunggah dinormalisasi dengan Pillow melalui rotasi EXIF, konversi RGB, dan *resize* langsung ke 224 × 224 dengan interpolasi bilinear sebelum masuk ke model.
4. **Memberikan informasi hasil yang lengkap.** Selain nominal, aplikasi menampilkan tingkat keyakinan, badge interpretasi hasil, probabilitas tiap kelas, riwayat pemindaian terakhir, dan perkiraan nilai dalam Dolar AS (USD).
5. **Menjaga keandalan layanan.** Aplikasi menangani berkas tidak valid, ukuran berkas berlebih, kegagalan inferensi, serta kegagalan pengambilan kurs dengan pesan atau nilai fallback yang jelas.
6. **Menyiapkan jalur deployment tanpa Docker.** Konfigurasi build dan layanan disediakan untuk Railway menggunakan Nixpacks, dengan port yang mengikuti variabel lingkungan `PORT` dan *health check* bawaan Streamlit.

### 6.2 Platform Yang Digunakan

| Komponen | Teknologi / Versi | Peran |
|---|---|---|
| Framework aplikasi | **Streamlit 1.69.0** | Antarmuka web, pengunggah berkas, pengelolaan *session state*, dan server aplikasi |
| Runtime | **Python 3.12.10** | Menjalankan antarmuka dan inferensi dalam satu proses |
| Framework ML | **TensorFlow-CPU 2.22.1**, **NumPy 2.5.5** | Memuat `model_v2.keras` dan menjalankan inferensi di CPU |
| Pengolahan citra | **Pillow 13.0.0** | Rotasi EXIF, konversi RGB, dan *resize* 224 × 224 (bilinear) |
| Model | `model_v2.keras` (MobileNetV2 + *Rescaling* ter-*bake*) | Klasifikasi 7 nominal rupiah |
| Daftar kelas | `class_names.json` | Urutan kelas output model |
| Unggah berkas | `st.file_uploader` dan `.streamlit/config.toml` | Menerima JPG/PNG/WebP melalui tombol atau *drag-and-drop*; batas 10 MB |
| Penyimpanan riwayat | `st.session_state` (`history`) | Menyimpan maksimal 5 riwayat pemindaian per sesi |
| Kurs USD | `open.er-api.com` melalui `urllib.request` | Kurs live IDR→USD, cache 1 jam, kurs terakhir saat gagal, fallback Rp 18.400/USD |
| Sistem operasi lokal | Windows | Lingkungan pengembangan dan pengujian |
| Port layanan | **8501** (lokal); **$PORT** (Railway) | Port HTTP aplikasi |

*Sumber: `streamlit_app.py`, `requirements.txt`, `.streamlit/config.toml`.*

### 6.3 Struktur Berkas Setelah Migrasi

```text
streamlit_app.py          # antarmuka, praproses, inferensi, kurs USD, riwayat
model_v2.keras            # model MobileNetV2 hasil transfer learning
class_names.json          # urutan 7 kelas nominal
requirements.txt          # streamlit, tensorflow-cpu, pillow, numpy
.streamlit/config.toml    # batas unggah 10 MB, tema, telemetri
```

Berkas stack lama (`backend/server.js`, `backend/inference_worker.py`, folder `public/`, `package.json`, `package-lock.json`, dan `node_modules/`) telah **dihapus**. Dengan demikian, repositori tidak lagi membutuhkan Node.js maupun npm pada saat build atau runtime.

### 6.4 Arsitektur Aplikasi Satu-Stack Python

Arsitekturnya berbeda dengan sebelumnya (Node.js + Python worker terpisah) menjadi satu proses Streamlit yang menangui seluruh alur:

1. **Lapisan antarmuka (`streamlit_app.py`).** Streamlit merender top bar, panel **SCANNER UANG** di kolom kiri, dan panel **HASIL PEMERIKSAAN** di kolom kanan. Gaya kustom disuntikkan melalui `st.markdown`. Berkas diunggah melalui `st.file_uploader` dengan tipe `jpg`, `jpeg`, `png`, dan `webp`. Setelah berkas valid, Pillow membuka dan mengoreksi orientasi gambar untuk pratinjau, lalu `st.image` menampilkannya.
2. **Pengelolaan state sesi.** Hasil prediksi terakhir, riwayat maksimal lima entri, pesan kesalahan pemindaian, dan ID berkas terakhir disimpan di `st.session_state`. Perubahan berkas unggahan membersihkan pesan kesalahan sebelumnya. Riwayat bersifat per sesi dan tidak disimpan permanen; memuat ulang halaman atau membuka sesi baru dapat memulai riwayat kosong.
3. **Pemuatan model dan inferensi.** `load_model` didekorasi `@st.cache_resource` agar `model_v2.keras` dimuat sekali per proses server, sedangkan `load_class_names` memakai `@st.cache_data`. Saat pengguna menekan **SCAN SEKARANG**, fungsi `run_scan` menampilkan indikator `"Sedang menganalisis citra..."`, membaca gambar sebagai RGB, melakukan *resize* ke 224 × 224 dengan interpolasi bilinear, mengubahnya menjadi array `float32`, dan memanggil model secara langsung. Hasil berupa kelas dengan probabilitas tertinggi (`nominal`), `confidence`, `confidencePercent`, dan probabilitas ketujuh kelas.
4. **Kurs dan konversi USD.** Fungsi `_fetch_usd_rate` mengambil kurs IDR per 1 USD dari `https://open.er-api.com/v6/latest/USD` dengan batas waktu 5 detik. `get_usd_rate` menyimpan kurs live di cache modul (`_RATE_CACHE`) yang dilindungi `_RATE_LOCK` selama 1 jam. Jika pengambilan gagal dan sudah ada kurs terakhir, kurs tersebut dipakai kembali dengan status `cached` dan dicoba ulang setiap 5 menit. Jika belum ada kurs sama sekali, aplikasi memakai fallback Rp 18.400/USD dengan status `fallback`. Nilai USD dihitung sebagai nominal dibagi kurs dan ditampilkan bersama catatan kurs yang dibulatkan ke rupiah penuh.
5. **Penanganan kesalahan.** Berkas yang tidak dapat dibaca sebagai gambar menampilkan pesan `"Gambar tidak dapat dibaca. Pastikan file adalah gambar JPG, PNG, atau WebP yang valid."` dan tombol scan tetap nonaktif. Kegagalan saat inferensi ditangkap dan ditampilkan sebagai `"Gagal memproses gambar: ..."`. Kesalahan tersebut dibersihkan ketika pengguna mengunggah berkas baru.
6. **Konfigurasi aplikasi.** `.streamlit/config.toml` menetapkan `maxUploadSize = 10`, tema warna, dan menonaktifkan pengumpulan statistik penggunaan. `requirements.txt` mengunci versi Streamlit, TensorFlow CPU, Pillow, dan NumPy.

**Alur data satu proses:**

```text
Perambran (Streamlit UI)
   │ unggah JPG/PNG/WebP (maks. 10 MB)
   ▼
streamlit_app.py ──► validasi & praproses gambar (Pillow)
   │ klik SCAN SEKARANG
   ▼
Pillow: EXIF transpose → RGB → resize 224×224 BILINEAR → float32
   ▼
TensorFlow: model_v2.keras (MobileNetV2) → probabilitas 7 kelas
   ▼
Hasil prediksi + kurs USD (cache / fallback) → session_state
   ▼
Tampilan hasil, probabilitas tiap kelas, dan riwayat (maks. 5)
```

Berbeda dengan arsitektur sebelumnya, **tidak ada permintaan HTTP ke endpoint `/api/predict` atau `/api/rate`, tidak ada berkas sementara, dan tidak ada komunikasi `stdin`/`stdout` antara server web dan *worker* Python**. Seluruh alur berjalan di dalam proses Streamlit.

### 6.2 Deployment Lokal

Pada komputer pengembangan, aplikasi dijalankan dengan:

```powershell
.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

Aplikasi diakses melalui `http://localhost:8501`. Streamlit menyediakan endpoint kesehatan `/_stcore/health` yang mengembalikan `ok` ketika server siap.

### 6.3 Catatan Deployment

> **Catatan:** Konfigurasi deployment Railway (`nixpacks.toml` dan `railway.json`) telah **dihapus dari repositori**. Aplikasi kini berjalan sebagai stack Python satu-stack saja, tanpa Docker. Jika diperlukan deployment ke Railway, konfigurasi baru harus dibuat secara manual dengan `nixpacks.toml` yang menginstal Python 3.12, `gcc`, dan dependensi dari `requirements.txt`, serta perintah start `streamlit run streamlit_app.py --server.address 0.0.0.0 --server.port ${PORT:-8501} --server.headless true`. Konfigurasi `railway.json` harus men-set `builder: NIXPACKS` dan `healthcheckPath: /_stcore/health`. Aplikasi kini berjalan sebagai stack Python satu-stack saja, tanpa Docker.

### 6.4 Alur Penggunaan Oleh Pengguna

1. **Membuka aplikasi.** Pengguna membuka `http://localhost:8501` di peramban. Halaman menampilkan top bar **RupiahVision**, panel **SCANNER UANG** dengan area unggah dan pratinjau, serta panel **HASIL PEMERIKSAAN** yang masih kosong.
2. **Mengunggah gambar.** Pengguna menekan tombol **Upload** pada area unggah atau menyeret dan melepas (*drag-and-drop*) berkas gambar ke area tersebut. Format yang diterima adalah JPG, JPEG, PNG, atau WebP dengan ukuran maksimal 10 MB. Berkas di luar format tersebut ditolak oleh pengunggah; berkas yang melebihi batas ukuran ditolak oleh konfigurasi Streamlit.
3. **Pratinjau gambar.** Setelah berkas valid dipilih, gambar ditampilkan pada area pratinjau beserta nama berkasnya, dan tombol **SCAN SEKARANG** menjadi aktif. Jika berkas tidak dapat dibaca sebagai gambar, muncul pesan kesalahan dan tombol scan tetap nonaktif. Mengunggah berkas valid berikutnya membersihkan pesan tersebut.
4. **Menjalankan scan.** Pengguna menekan **SCAN SEKARANG**. Tombol dinonaktifkan sementara dan aplikasi menampilkan indikator `"Sedang menganalisis citra..."`. Pada pemindaian pertama, model dimuat terlebih dahulu (beberapa detik); pemindaian berikutnya memakai model yang sudah tersimpan di cache.
5. **Melihat hasil.** Setelah inferensi selesai, panel hasil menampilkan:
   - Nominal yang terdeteksi, misalnya **Rp 100.000**;
   - Perkiraan nilai dalam Dolar AS, misalnya **≈ $5.42**, beserta catatan kurs **Perkiraan kurs: Rp 18.439 = $1**;
   - **Tingkat keyakinan** dalam persen beserta bilah progres;
   - Badge **"Hasil cukup yakin"** jika confidence ≥ 80%, atau **"Perlu pemeriksaan ulang"** jika confidence < 80%;
   - Panel *Lihat probabilitas tiap kelas* yang dapat dibuka untuk melihat distribusi probabilitas ketujuh nominal.
6. **Riwayat pemindaian.** Setiap hasil yang berhasil ditambahkan ke bagian **Riwayat terakhir** (maksimal 5 entri) dan disimpan di `session_state`. Pengguna dapat menghapus riwayat dengan menekan tombol **Hapus**; hasil prediksi terakhir di panel tetap ditampilkan. Riwayat tidak bertahan setelah sesi berakhir atau halaman dimuat ulang.
7. **Penanganan kesalahan.** Jika inferensi gagal, muncul pesan `"Gagal memproses gambar: ..."` dan riwayat tidak bertambah. Jika layanan kurs gagal diakses, aplikasi tetap menampilkan perkiraan USD memakai kurs terakhir yang valid atau fallback Rp 18.400/USD tanpa menghentikan proses prediksi.

**Diagram alur penggunaan:**

```mermaid
flowchart TD
    A[Buka aplikasi Streamlit di browser] --> B[Unggah atau seret gambar JPG/PNG/WebP maks. 10 MB]
    B --> C{Gambar valid?}
    C -- Tidak --> D[Pesan kesalahan; tombol scan nonaktif]
    C -- Ya --> E[Pratinjau gambar & tombol SCAN aktif]
    E --> F[Klik SCAN SEKARANG]
    F --> G[Streamlit: praproses Pillow + inferensi TensorFlow + kurs USD]
    G --> H[Hasil: nominal, perkiraan USD, confidence, badge, probabilitas]
    H --> I[Riwayat 5 terakhir di session_state]
    I --> J[Selesai / unggah gambar lain]
```

**Perubahan fitur terbaru.** Fitur **scan kamera** (tombol *Buka Kamera*, elemen `<video>`, dan pengambilan gambar melalui kamera) telah dihapus dari aplikasi. Dengan demikian, satu-satunya cara memasukkan citra adalah melalui unggah berkat atau *drag-and-drop*. Antarmuka Streamlit tidak memuat elemen kamera/video, dan alur penggunaan di atas sepenuhnya menggunakan mekanisme unggah gambar.

**Contoh perhitungan konversi USD.** Pada saat pengujian, kurs live yang diperoleh adalah `idrPerUsd = 18438,856165`. Untuk nominal terdeteksi Rp 100.000, nilai Dolar AS dihitung sebagai:

$$\text{USD} = \frac{100.000}{18.438,856165} \approx 5{,}42$$

Nilai tersebut ditampilkan pada antarmuka sebagai `≈ $5.42`. Untuk nominal Rp 2.000, hasilnya adalah `≈ $0.11`.

---

# Catatan untuk Penulis

1. **Konfigurasi Railway telah dihapus.** Bagian 6.3 (dan 6.1 poin 6) memuat penanda bahwa berkas `nixpacks.toml` dan `railway.json` telah dihapus dari repositori. Aplikasi kini berjalan sebagai stack Python satu-stack saja. Jika diperlukan deployment ke Railway, konfigurasi baru harus dibuat secara manual.
2. **Tangkapan layar antarmuka belum disertakan.** Repositori tidak memuat berkas screenshot UI. Disarankan menambahkan tangkapan layar halaman utama, hasil prediksi, panel probabilitas, dan riwayat pada Bab VI (misalnya Gambar 6.1–6.4), lalu merujuknya di Subbab 6.4.
3. **Sitasi ilmiah.** Teks ini belum memuat daftar pustaka. Tambahkan sitasi yang benar-benar relevan, misalnya untuk MobileNetV2 (Sandler dkk., 2018) dan konsep *transfer learning*, lalu ganti penanda `[SITASI DIPERLUKAN]` pada Subbab 4.1.1.
4. **Identitas dan format institusi.** Nama penulis, NIM, program studi, universitas, dosen pembimbing, serta format penomoran bab/tabel/gambar belum dimasukkan karena tidak tersedia di repositori. Sesuaikan dengan pedoman penulisan institusi.
5. **Data yang perlu dikonfirmasi:**
   - Tanggal dan lingkungan pengujian dunia nyata (Tabel 5.3) tercatat pada 29 Desember 2026 menggunakan Windows, Python 3.12.10, Streamlit 1.69.0, dan TensorFlow CPU 2.22.1; sesuaikan bila laporan menggunakan tanggal atau lingkungan lain.
   - Waktu inferensi pada Tabel 5.3 diukur pada fungsi inferensi setelah model termuat dan tidak mencakup latensi unggah maupun render antarmuka. Jika diperlukan, lakukan pengukuran *end-to-end* dari klik tombol hingga hasil tampil.
   - Temuan duplikasi data (150 pasangan nama dasar sama dan 137 kelompok file identik yang melibatkan 279 file) merupakan hasil pemeriksaan langsung terhadap folder `Uang Baru`; pertimbangkan apakah akan ditindaklanjuti dengan pembersihan dataset sebelum pelatihan ulang.
6. **Ketidakkonsistenan sumber:** Berkas `data_preprocessing.ipynb` memuat narasi yang menyebut kelas `2k` hanya memiliki 75 gambar (5,85%), sedangkan output aktual `data_understanding.ipynb` menunjukkan `2k` berjumlah 372 gambar dan kelas terkecil adalah `50k` (171 gambar). Laporan ini menggunakan angka aktual dari `data_understanding.ipynb`.
7. **Catatan migrasi Streamlit.** Aplikasi kini menggunakan satu stack Python (Streamlit + TensorFlow + Pillow). Berkas Node.js/Express dan frontend statis telah dihapus. Riwayat pemindaian tidak lagi disimpan di `localStorage`, melainkan di `st.session_state`, sehingga bersifat sementara per sesi. Konfigurasi deployment Railway (`nixpacks.toml`, `railway.json`) telah dihapus dari repositori; jika diperlukan, konfigurasi baru harus dibuat secara manual.
8. **Berkas yang dihasilkan:** `Laporan_RupiahVision_Streamlit.md` (dokumen ini). Gambar yang dirujuk: `training_history_v2.png` dan `confusion_matrix_v2.png` (path relatif `../` dari folder `laporan/`).

---
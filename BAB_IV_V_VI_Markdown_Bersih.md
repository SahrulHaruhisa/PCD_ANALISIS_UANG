# BAB IV --- MODELING

## 4.1 Algoritma / Teknik yang Digunakan

### 4.1.1 Jenis Algoritma

Algoritma yang digunakan pada penelitian ini adalah **Convolutional
Neural Network (CNN)** untuk tugas **klasifikasi citra multi-kelas**
(*multi-class image classification*). Model menerima satu citra uang
rupiah sebagai masukan dan menghasilkan satu label nominal dari tujuh
kelas yang tersedia, yaitu `100k`, `10k`, `1k`, `20k`, `2k`, `50k`, dan
`5k`. Pendekatan ini berbeda dengan deteksi objek (*object detection*)
maupun pengenalan karakter optis (*optical character recognition*/OCR);
model tidak mencari lokasi objek di dalam citra, melainkan mempelajari
pola visual keseluruhan citra lalu menentukan probabilitas keanggotaan
pada setiap kelas nominal.

Secara lebih spesifik, arsitektur yang dipakai adalah **MobileNetV2**
yang telah dipralatih (*pretrained*) pada dataset ImageNet, kemudian
dimodifikasi dengan *classification head* khusus untuk tujuh kelas
nominal rupiah \[`[SITASI DIPERLUKAN: MobileNetV2]`\]. Model dibangun
dengan alur sebagai berikut:

1.  **Input layer** menerima citra berukuran 224 × 224 piksel dengan
    tiga kanal warna (RGB).
2.  **Base model MobileNetV2** (`include_top=False`) mengekstraksi fitur
    visual dari citra. Pada tahap pertama pelatihan, seluruh layer base
    model dibekukan (*frozen*) sehingga berperan sebagai *feature
    extractor* tetap.
3.  **GlobalAveragePooling2D** mereduksi peta fitur berukuran 7 × 7 ×
    1280 menjadi vektor berdimensi 1280.
4.  **Dense layer** berisi 256 neuron dengan fungsi aktivasi ReLU dan
    regularisasi L2 sebesar 1 × 10⁻⁴.
5.  **Dropout** sebesar 0,3 diterapkan untuk mengurangi risiko
    *overfitting*.
6.  **Output layer** berisi 7 neuron dengan fungsi aktivasi *softmax*
    yang menghasilkan distribusi probabilitas untuk ketujuh kelas
    nominal. Kelas dengan probabilitas tertinggi dipilih sebagai hasil
    prediksi, sedangkan nilai probabilitas tertinggi tersebut menjadi
    skor keyakinan (*confidence*).

Tabel 4.1 merangkum susunan layer dan jumlah parameter model.

**Tabel 4.1 Arsitektur Model RupiahVision (MobileNetV2 + Custom Head)**

  -----------------------------------------------------------------------------------
  Layer                            Output Shape     Jumlah Parameter Keterangan
  ------------------------ -------------------- -------------------- ----------------
  Input                           (224, 224, 3)                    0 Citra RGB 224 ×
                                                                     224

  MobileNetV2                      (7, 7, 1280)            2.257.984 Base model;
  (`include_top=False`,                                              dibekukan pada
  weights ImageNet)                                                  Phase 1

  GlobalAveragePooling2D               \(1280\)                    0 Mereduksi peta
                                                                     fitur

  Dense (ReLU, L2 1e-4)                 \(256\)              327.936 Classification
                                                                     head

  Dropout (0,3)                         \(256\)                    0 Regularisasi

  Dense (Softmax)                         \(7\)                1.799 Output
                                                                     probabilitas 7
                                                                     kelas

  **Total**                                 ---        **2.587.719** Phase 1
                                                                     *trainable*:
                                                                     329.735
                                                                     parameter
  -----------------------------------------------------------------------------------

*Sumber: output `model.summary()` pada `app_v2 (1).ipynb`.*

Pada tahap kedua, sebagian layer base model dibuka untuk *fine-tuning*,
yaitu **54 dari 154 layer** (mulai indeks layer ke-100). Model final
disimpan sebagai `model_v2.keras` dengan layer preprocessing
`Rescaling(1/127.5, offset=-1)` yang sudah tertanam di dalam model,
sehingga citra dengan rentang piksel \[0, 255\] dapat langsung diproses
oleh model tanpa preprocessing tambahan di sisi pemanggil.

### 4.1.2 Alasan Memilih Algoritma

Pemilihan MobileNetV2 dengan skema *transfer learning* didasarkan pada
beberapa pertimbangan berikut.

1.  **Jumlah data terbatas per kelas.** Dataset terdiri atas 2.465 citra
    yang terbagi ke dalam tujuh kelas, dengan rata-rata sekitar 352
    citra per kelas dan kelas terkecil hanya 171 citra. Melatih CNN dari
    nol pada data sekecil itu berisiko menghasilkan ekstraksi fitur yang
    belum matang dan mudah *overfitting*. Model yang telah dilatih pada
    ImageNet telah mempelajari fitur umum seperti tepi, tekstur, gradasi
    warna, dan bentuk, sehingga dapat dimanfaatkan sebagai titik awal
    yang kuat.
2.  **Karakteristik visual uang rupiah.** Setiap nominal memiliki warna
    dominan, ornamen, dan pola cetak yang khas. Fitur-fitur tersebut
    dapat ditangkap oleh konvolusi berlapis, terutama setelah layer
    teratas base model di-*fine-tune* dengan data uang rupiah.
3.  **Efisiensi komputasi dan ukuran model.** MobileNetV2 menggunakan
    *depthwise separable convolution* dan *inverted residual block*
    sehingga jumlah parameternya relatif kecil (sekitar 2,26 juta
    parameter pada base model) dan ringan untuk inferensi. Hal ini
    penting karena aplikasi dijalankan pada komputer lokal tanpa GPU dan
    model harus dimuat oleh *worker* Python yang melayani permintaan
    web.
4.  **Kesesuaian ukuran input.** MobileNetV2 dirancang untuk citra
    berukuran 224 × 224 piksel. Ukuran ini juga jauh lebih kecil
    daripada resolusi asli dataset (rata-rata 2.690 × 2.286 piksel),
    sehingga biaya komputasi pelatihan dan inferensi menjadi lebih
    rendah.
5.  **Kebutuhan regularisasi.** Kombinasi Dropout 0,3, regularisasi L2
    pada layer Dense, augmentasi data, serta *early stopping* dan
    penyesuaian *learning rate* membantu mengendalikan *overfitting*
    pada dataset yang tidak seimbang.
6.  **Pertimbangan alternatif.** Arsitektur yang lebih berat seperti VGG
    atau ResNet dengan lapisan lebih dalam tidak dipilih karena
    keterbatasan sumber daya pelatihan (CPU) dan ukuran dataset yang
    moderat. Pendekatan berbasis OCR atau deteksi objek juga tidak
    dipilih karena tugas utama pada dataset ini adalah mengenali nominal
    dari citra uang yang sudah terfokus, bukan membaca teks pada latar
    belakang kompleks.

*Catatan: pemilihan di atas merupakan pertimbangan desain, bukan hasil
perbandingan eksperimen terkontrol antararsitektur, karena repositori
ini tidak menyimpan hasil benchmark arsitektur lain.*

### 4.1.3 Teknik yang Digunakan

Beberapa teknik utama digunakan secara bersamaan dalam proses pemodelan:

1.  **Transfer learning dua tahap.** Phase 1 melatih *classification
    head* saja dengan base model dibekukan. Phase 2 membuka sebagian
    layer base model (54 dari 154 layer) dan melakukan *fine-tuning*
    dengan *learning rate* yang lebih kecil. Strategi ini menjaga fitur
    ImageNet tetap stabil pada awal pelatihan sekaligus memungkinkan
    adaptasi fitur tingkat tinggi terhadap karakteristik uang rupiah.

2.  **Preprocessing citra.** Citra distandardisasi ke mode RGB dan
    orientasi EXIF dikoreksi menggunakan `ImageOps.exif_transpose`. Pada
    pipeline pelatihan, `image_dataset_from_directory` mengubah ukuran
    citra menjadi 224 × 224 piksel. Normalisasi memakai
    `tf.keras.applications.mobilenet_v2.preprocess_input` yang memetakan
    intensitas piksel ke rentang \[−1, 1\] melalui rumus:

    $$x_{\text{norm}} = \frac{x}{127{,}5} - 1$$

    Pada model final, fungsi rescaling tersebut sudah dibakukan ke dalam
    model (`Rescaling(1/127.5, offset=-1)`).

3.  **Augmentasi data dinamis.** Augmentasi hanya diterapkan pada data
    latih dan aktif secara acak selama pelatihan:
    `RandomFlip('horizontal_and_vertical')`, `RandomRotation(0.15)`,
    `RandomZoom(0.15)`, `RandomContrast(0.1)`, dan
    `RandomBrightness(0.1)`. Augmentasi bertujuan mensimulasikan variasi
    orientasi, jarak pengambilan, kontras, dan pencahayaan, sekaligus
    membantu mengurangi dampak ketidakseimbangan jumlah data antar
    kelas.

4.  **Pipeline `tf.data`.** Data dimuat dalam batch 32, dipetakan secara
    paralel dengan `num_parallel_calls=tf.data.AUTOTUNE`, lalu
    di-*prefetch* dengan `tf.data.AUTOTUNE` agar proses pelatihan tidak
    tertahan oleh I/O disk.

5.  **Regularisasi.** Dropout 0,3 pada *head* dan regularisasi L2 (1 ×
    10⁻⁴) pada layer Dense digunakan untuk menekan *overfitting*.

6.  **Fungsi loss dan optimizer.** Pelatihan memakai *loss*
    `categorical_crossentropy`, optimizer Adam, dan metrik *accuracy*.

7.  **Callbacks pelatihan.** `EarlyStopping` memantau `val_loss` dengan
    `restore_best_weights=True`; `ReduceLROnPlateau` menurunkan
    *learning rate* sebanyak faktor 0,5 ketika `val_loss` tidak membaik;
    dan `ModelCheckpoint` menyimpan bobot dengan `val_accuracy` terbaik
    ke `model_v2.keras`.

8.  **Evaluasi.** Evaluasi memakai *hold-out validation* (20% data),
    metrik *accuracy* dan *loss*, metrik per kelas (*precision*,
    *recall*, *F1-score*), serta *confusion matrix*.

------------------------------------------------------------------------

## 4.2 Proses Pembagian Dataset

Dataset RupiahVision terdiri atas **2.465 citra** yang terbagi ke dalam
**7 kelas nominal**. Distribusi jumlah citra setiap kelas ditunjukkan
pada Tabel 4.2.

**Tabel 4.2 Distribusi Jumlah Citra per Kelas**

  Kelas         Jumlah Citra    Persentase
  ----------- -------------- -------------
  100k                   227         9,21%
  10k                    471        19,11%
  1k                     484        19,63%
  20k                    271        10,99%
  2k                     372        15,09%
  50k                    171         6,94%
  5k                     469        19,03%
  **Total**        **2.465**   **100,00%**

*Sumber: output `data_understanding.ipynb`.*

Berdasarkan Tabel 4.2 terlihat bahwa distribusi data tidak seimbang.
Kelas `1k` memiliki citra terbanyak (484 citra; 19,63%), sedangkan kelas
`50k` memiliki citra paling sedikit (171 citra; 6,94%). Kelas `100k` dan
`20k` juga tergolong lebih sedikit dibandingkan kelas lainnya.
Ketidakseimbangan ini perlu diperhatikan karena dapat memengaruhi
kemampuan model dalam mengenali kelas minoritas.

Pembagian data dilakukan menggunakan fungsi
`tf.keras.utils.image_dataset_from_directory` dengan parameter
`validation_split=0.2`, `seed=42`, `shuffle=True` (nilai bawaan),
`image_size=(224, 224)`, `batch_size=32`, `label_mode='categorical'`,
dan urutan kelas `['100k', '10k', '1k', '20k', '2k', '50k', '5k']`.
Hasil pembagian adalah sebagai berikut:

-   **Data latih:** 1.972 citra (62 batch).
-   **Data validasi:** 493 citra (16 batch).
-   **Rasio:** 80% data latih dan 20% data validasi.
-   **Tidak ada test set terpisah:** seluruh data yang tersedia hanya
    dibagi menjadi data latih dan data validasi.

Karena `image_dataset_from_directory` tidak secara eksplisit melakukan
*stratified split* per kelas, proporsi validasi tiap kelas tidak persis
sama dengan 20%. Tabel 4.3 merinci jumlah data latih dan validasi per
kelas. Jumlah data validasi per kelas diperoleh dari *support* pada
*confusion matrix* dan metrik per kelas di `app_v2 (1).ipynb`, sedangkan
jumlah data latih merupakan selisih antara total citra dan data
validasi.

**Tabel 4.3 Pembagian Data Latih dan Validasi per Kelas**

  Kelas             Total   Data Latih   Data Validasi   Proporsi Validasi
  ----------- ----------- ------------ --------------- -------------------
  100k                227          184              43              18,94%
  10k                 471          389              82              17,41%
  1k                  484          376             108              22,31%
  20k                 271          225              46              16,97%
  2k                  372          287              85              22,85%
  50k                 171          146              25              14,62%
  5k                  469          365             104              22,17%
  **Total**     **2.465**    **1.972**         **493**          **20,00%**

*Sumber: total dari `data_understanding.ipynb`; support validasi dari
output evaluasi `app_v2 (1).ipynb`; data latih dihitung sebagai total
dikurangi data validasi.*

Tabel 4.3 menunjukkan bahwa proporsi validasi tiap kelas bervariasi
antara 14,62% (`50k`) hingga 22,85% (`2k`). Kelas `50k` yang memang
paling sedikit justru memperoleh porsi validasi paling kecil (25 citra),
sehingga setiap satu kesalahan pada kelas tersebut berdampak cukup besar
pada nilai *recall* (4 poin persentase). Sebaliknya, kelas `2k`
memperoleh 85 citra validasi.

Selain ketidakseimbangan kelas, pemeriksaan integritas dataset juga
menemukan indikasi duplikasi data:

-   Terdapat **150 kelompok file dengan nama dasar sama** yang
    berpasangan dalam format `.jpg`/`.jpeg` dan `.png` (total 300 file),
    misalnya `09BFF72C-18E5-4707-89E0-650F2CA898BF.jpg` dan
    `09BFF72C-18E5-4707-89E0-650F2CA898BF.png`.
-   Pemeriksaan hash MD5 terhadap seluruh 2.465 file menemukan **137
    kelompok file identik** yang melibatkan **279 file** (misalnya
    `UANG RUPOAH 100K  (1).jpeg` dan `UANG RUPOAH 100K  (3).jpeg` yang
    identik).

Temuan duplikasi ini penting karena pembagian data dilakukan secara acak
pada tingkat file. Jika file duplikat terpisah antara data latih dan
data validasi, model dapat "mengenali" citra yang sama dan akurasi
validasi berpotensi menjadi lebih optimistis. Risiko ini dibahas lebih
lanjut pada Subbab 4.4 dan 5.4.

------------------------------------------------------------------------

## 4.3 Proses Pelatihan Model

Pelatihan dijalankan menggunakan **TensorFlow 2.22.1** dan **Python
3.12.10** pada sistem operasi Windows tanpa GPU. Peringatan dari
TensorFlow menunjukkan bahwa dukungan GPU native Windows tidak tersedia
untuk TensorFlow versi 2.11 ke atas, sehingga seluruh proses pelatihan
dan inferensi berjalan di CPU. Pustaka pendukung yang tercatat pada
notebook antara lain NumPy 2.5.5, Pillow 13.0.0, dan Matplotlib.

### 4.3.1 Konfigurasi Pelatihan

Konfigurasi utama pelatihan dirangkum pada Tabel 4.4.

**Tabel 4.4 Konfigurasi Hyperparameter Pelatihan**

  -----------------------------------------------------------------------
  Parameter               Phase 1 (Head)          Phase 2 (Fine-tuning)
  ----------------------- ----------------------- -----------------------
  Ukuran input            224 × 224 × 3           224 × 224 × 3

  Batch size              32                      32

  Maksimum epoch          20                      30

  Optimizer               Adam                    Adam

  Learning rate awal      1 × 10⁻³                1 × 10⁻⁴

  Fungsi loss             Categorical             Categorical
                          crossentropy            crossentropy

  Metrik                  Accuracy                Accuracy

  Base model              Dibekukan seluruhnya    54 dari 154 layer
                                                  dibuka (mulai indeks
                                                  100)

  EarlyStopping           `val_loss`, patience 5, `val_loss`, patience 7,
                          restore best weights    restore best weights

  ReduceLROnPlateau       factor 0,5; patience 3; factor 0,5; patience 4;
                          min_lr 1 × 10⁻⁶         min_lr 1 × 10⁻⁷

  ModelCheckpoint         ---                     `val_accuracy` terbaik
                                                  → `model_v2.keras`
  -----------------------------------------------------------------------

*Sumber: sel konfigurasi dan sel pelatihan pada `app_v2 (1).ipynb`.*

### 4.3.2 Tahap Pelatihan

**Phase 1 --- Pelatihan Classification Head.** Pada tahap ini seluruh
layer MobileNetV2 dibekukan, sehingga hanya 329.735 parameter pada
*head* yang dapat dilatih. Pelatihan berlangsung selama 20 epoch penuh.
Training accuracy meningkat dari 72,72% pada epoch pertama menjadi
99,59% pada epoch terakhir, sedangkan validation accuracy meningkat dari
86,41% menjadi 94,52%. Validation loss terbaik pada Phase 1 adalah
0,2191 (epoch 19). `ReduceLROnPlateau` menurunkan *learning rate* dua
kali, yaitu pada epoch 14 (dari 1 × 10⁻³ menjadi 5 × 10⁻⁴) dan epoch 18
(menjadi 2,5 × 10⁻⁴).

**Phase 2 --- Fine-tuning.** Base model dibuka sebagian, yaitu 54 dari
154 layer mulai indeks layer ke-100, lalu model dikompilasi ulang dengan
*learning rate* 1 × 10⁻⁴. Pelatihan dijadwalkan maksimal 30 epoch,
tetapi berhenti lebih awal pada epoch ke-21 karena *early stopping*.
Pada awal *fine-tuning* (epoch 1 Phase 2), training accuracy sempat
turun ke 88,74% dan loss naik ke 0,4713 akibat perubahan bobot yang
cukup besar. Selanjutnya performa naik kembali: validation accuracy
terbaik mencapai **98,99% (0,98986)** pada epoch ke-14 Phase 2 dengan
validation loss **0,0797**, dan bobot terbaik tersebut disimpan oleh
`ModelCheckpoint` ke `model_v2.keras`. `ReduceLROnPlateau` kembali
menurunkan *learning rate* pada epoch 8 (menjadi 5 × 10⁻⁵) dan epoch 18
(menjadi 2,5 × 10⁻⁵).

Ringkasan hasil kedua fase ditunjukkan pada Tabel 4.5.

**Tabel 4.5 Ringkasan Hasil Pelatihan Dua Fase**

  -----------------------------------------------------------------------
  Indikator                             Phase 1                   Phase 2
  ------------------- ------------------------- -------------------------
  Jumlah epoch                       20 dari 20         21 dari 30 (early
  dijalankan                                                    stopping)

  Training accuracy                      99,59%                   100,00%
  akhir                                         

  Validation accuracy                    94,52%                **98,99%**
  terbaik                                       

  Validation loss             0,2191 (epoch 19)      **0,0797** (epoch 14
  terbaik                                                        Phase 2)

  Learning rate akhir                2,5 × 10⁻⁴                2,5 × 10⁻⁵

  Bobot disimpan                            ---          `model_v2.keras`
                                                   (val_accuracy terbaik)
  -----------------------------------------------------------------------

*Sumber: output pelatihan `app_v2 (1).ipynb`.*

Grafik riwayat pelatihan ditampilkan pada Gambar 4.1.

![Gambar 4.1 Grafik accuracy dan loss pelatihan MobileNetV2 dua
fase](../training_history_v2.png)

*Gambar 4.1 Training History --- MobileNetV2 Transfer Learning (sumber:
`training_history_v2.png`). Garis vertikal putus-putus menandai awal
Phase 2 (fine-tuning).*

Pada Gambar 4.1 terlihat bahwa kurva *training accuracy* naik cepat pada
Phase 1 dan mendekati 1,0, sementara kurva validasi tertinggal di
kisaran 0,90--0,95. Memasuki Phase 2, terjadi penurunan performa
sementara pada epoch pertama karena sebagian layer base model dibuka dan
bobotnya menyesuaikan diri. Setelah itu kurva validasi naik dan mencapai
puncak 0,9899, sejalan dengan penurunan *loss* validasi hingga sekitar
0,08. Pada akhir pelatihan, *training accuracy* mencapai 1,00 dengan
*training loss* sekitar 0,04, sedangkan validasi berada sedikit di
bawahnya. Selisih ini menunjukkan adanya indikasi *overfitting* ringan,
tetapi masih terkendali dengan bantuan *early stopping*, *checkpoint*
bobot terbaik, dropout, regularisasi L2, dan augmentasi data.

### 4.3.3 Penyimpanan Model

Setelah evaluasi, model terbaik dimuat kembali dari `model_v2.keras`,
lalu layer preprocessing `Rescaling(scale=1.0/127.5, offset=-1.0)`
ditambahkan di depan model dan hasilnya disimpan kembali ke
`model_v2.keras`. Verifikasi pada beberapa sampel menunjukkan argmax
prediksi model hasil ekspor sama dengan pipeline pelatihan
(`[4 6 4 4]`). Selain model, disimpan pula `class_names.json` berisi
urutan kelas:

``` json
["100k", "10k", "1k", "20k", "2k", "50k", "5k"]
```

------------------------------------------------------------------------

## 4.4 Validasi

Strategi validasi yang digunakan adalah **hold-out validation** dengan
proporsi 20% data (493 citra) yang tidak digunakan untuk memperbarui
bobot pada tahap pelatihan. Data validasi dipakai untuk memantau
performa selama pelatihan, memilih bobot terbaik melalui
`ModelCheckpoint`, serta mengevaluasi model akhir.

Metrik yang digunakan dalam validasi meliputi:

1.  **Accuracy**, yaitu persentase prediksi benar dari seluruh data
    validasi.
2.  **Loss** (categorical crossentropy), yang mengukur seberapa baik
    distribusi probabilitas prediksi mendekati label sebenarnya.
3.  **Precision, Recall, dan F1-score per kelas**, untuk menilai
    performa tiap nominal secara terpisah, terutama pada kelas
    minoritas.
4.  **Confusion matrix 7 × 7**, untuk melihat pola kesalahan antarkelas.

Alasan penggunaan metrik per kelas adalah karena dataset tidak seimbang.
*Accuracy* saja dapat menutupi kelemahan pada kelas dengan jumlah sampel
sedikit, sehingga *precision*, *recall*, dan *F1-score* diperlukan untuk
gambaran yang lebih adil. *Confusion matrix* melengkapi analisis dengan
menunjukkan pasangan kelas yang sering tertukar.

Validasi ini memiliki beberapa keterbatasan yang perlu dicatat:

-   **Tidak ada test set independen.** Data validasi dipakai untuk
    memantau pelatihan sekaligus menjadi data evaluasi akhir, sehingga
    hasil evaluasi cenderung lebih optimistis dibandingkan performa pada
    data baru.
-   **Pembagian tidak eksplisit stratified.** Proporsi validasi antar
    kelas bervariasi (14,62%--22,85%), dan kelas minoritas `50k` hanya
    terwakili 25 citra.
-   **Potensi kebocoran data akibat duplikasi.** Terdapat 150 pasangan
    file bernama dasar sama (`.jpg`/`.png`) dan 137 kelompok file
    identik (279 file) di dalam dataset. Karena pembagian dilakukan acak
    per file, citra yang sama atau sangat mirip berpotensi masuk ke data
    latih dan validasi sekaligus.
-   **Karakteristik domain terbatas.** Berdasarkan
    `data_understanding.ipynb`, citra diambil dengan latar belakang
    seragam dan pencahayaan relatif merata. Kondisi dunia nyata dengan
    latar belakang kompleks, bayangan, lipatan, atau sudut pengambilan
    ekstrem belum terwakili secara memadai.

Hasil evaluasi model pada data validasi diuraikan pada Bab V.

------------------------------------------------------------------------

# BAB V --- EVALUATION

## 5.1 Grafik Validasi

Grafik validasi model ditunjukkan pada Gambar 5.1. Grafik ini memuat
kurva *accuracy* dan *loss* untuk data latih dan data validasi selama 41
epoch (20 epoch Phase 1 dan 21 epoch Phase 2).

![Gambar 5.1 Grafik accuracy dan loss pelatihan serta
validasi](../training_history_v2.png)

*Gambar 5.1 Grafik validasi model MobileNetV2 (sumber:
`training_history_v2.png`).*

Beberapa hal yang dapat disimpulkan dari grafik validasi:

1.  **Phase 1 (epoch 1--20):** *Training accuracy* naik pesat dari
    72,72% menjadi 99,59%, sedangkan *training loss* turun dari 0,8439
    menjadi 0,0599. Di sisi lain, *validation accuracy* naik dari 86,41%
    menjadi 94,52% dan *validation loss* turun dari 0,4930 menjadi
    0,2249 (terbaik 0,2191 pada epoch 19). Terjadi *gap* yang cukup
    lebar antara akurasi latih dan validasi pada akhir Phase 1, yang
    menandakan *head* mulai menghafal data latih.
2.  **Awal Phase 2 (epoch 21):** Ketika 54 layer base model dibuka dan
    *learning rate* diubah ke 1 × 10⁻⁴, *training accuracy* turun
    sementara menjadi 88,74% dan *training loss* melonjak ke 0,4713.
    *Validation accuracy* juga turun ke 92,70%. Penurunan sementara ini
    wajar terjadi karena bobot base model menyesuaikan diri dengan data
    baru.
3.  **Pemulihan dan puncak performa:** Setelah epoch pertama Phase 2,
    model kembali meningkat. *Validation accuracy* mencapai puncak
    **98,99%** pada epoch ke-14 Phase 2 (epoch total ke-34) dengan
    *validation loss* **0,0797**. Setelah itu *validation accuracy*
    berfluktuasi pada kisaran 98,17%--98,58% dan tidak lagi melampaui
    puncak tersebut.
4.  **Penghentian awal:** *EarlyStopping* dengan patience 7 menghentikan
    pelatihan pada epoch ke-21 Phase 2 setelah tujuh epoch
    berturut-turut tanpa perbaikan *val_loss*. Bobot terbaik dari epoch
    ke-14 dikembalikan dan disimpan.
5.  **Indikasi overfitting ringan:** Pada akhir pelatihan, *training
    accuracy* mencapai 100,00% dan *training loss* sekitar 0,04,
    sedangkan *validation accuracy* 98,99% dan *validation loss* sekitar
    0,08. Selisih ini menunjukkan model hampir menghafal data latih,
    meskipun performa validasi tetap tinggi. Penurunan *learning rate*
    oleh `ReduceLROnPlateau` (pada epoch 14 dan 18 Phase 1, serta epoch
    8 dan 18 Phase 2) membantu menstabilkan proses konvergensi.

------------------------------------------------------------------------

## 5.2 Hasil Evaluasi Klasifikasi

Evaluasi akhir dilakukan dengan memuat kembali model terbaik
(`model_v2.keras`) dan mengujinya pada 493 citra validasi. Hasil
evaluasi menunjukkan:

-   **Accuracy:** 98,99% (0,9899)
-   **Loss:** 0,0797
-   **Jumlah data validasi:** 493 citra
-   **Prediksi benar:** 488 citra
-   **Prediksi salah:** 5 citra

Tabel 5.1 menyajikan metrik *precision*, *recall*, dan *F1-score* untuk
setiap kelas nominal, dihitung dari *confusion matrix* pada Subbab 5.3
dan sesuai dengan output notebook.

**Tabel 5.1 Metrik Evaluasi Klasifikasi per Kelas**

  -------------------------------------------------------------------------------
  Kelas               Support         True    Precision       Recall     F1-score
                                  Positive                           
  -------------- ------------ ------------ ------------ ------------ ------------
  100k                     43           43       97,73%      100,00%       98,85%

  10k                      82           81      100,00%       98,78%       99,39%

  1k                      108          107      100,00%       99,07%       99,53%

  20k                      46           46       95,83%      100,00%       97,87%

  2k                       85           85      100,00%      100,00%      100,00%

  50k                      25           24      100,00%       96,00%       97,96%

  5k                      104          102       98,08%       98,08%       98,08%

  **Macro             **493**          ---   **98,81%**   **98,85%**   **98,81%**
  average**                                                          

  **Weighted          **493**          ---   **99,01%**   **98,99%**   **98,99%**
  average**                                                          

  **Accuracy**        **493**      **488**          ---          ---   **98,99%**
  -------------------------------------------------------------------------------

*Sumber: output per kelas pada `app_v2 (1).ipynb`; metrik agregat
dihitung dari confusion matrix.*

Analisis hasil evaluasi adalah sebagai berikut:

1.  **Performa keseluruhan sangat tinggi.** Akurasi 98,99% berarti hanya
    5 dari 493 citra validasi yang salah diklasifikasikan. *Weighted
    average* F1-score sebesar 98,99% menunjukkan performa yang konsisten
    pada distribusi kelas yang tidak seimbang, sedangkan *macro average*
    F1-score 98,81% menunjukkan rata-rata performa antar kelas juga
    tinggi.
2.  **Kelas dengan performa sempurna.** Kelas `2k` mencapai *precision*,
    *recall*, dan *F1-score* 100%. Kelas `100k` dan `20k` memiliki
    *recall* 100%, artinya tidak ada citra kedua kelas tersebut yang
    terlewat dari kelas aslinya. Kelas `1k` dan `10k` juga memiliki
    *precision* 100%.
3.  **Kelas dengan recall terendah.** Kelas `50k` memiliki *recall*
    terendah, yaitu 96,00%, karena 1 dari 25 citra validasi salah
    diprediksi. Angka ini perlu dibaca dengan hati-hati: karena
    *support*-nya kecil, satu kesalahan saja sudah menurunkan *recall*
    sebesar 4 poin persentase.
4.  **Kelas dengan precision terendah.** Kelas `20k` memiliki
    *precision* terendah (95,83%) karena menerima dua prediksi palsu,
    yaitu satu citra `1k` dan satu citra `5k` yang diprediksi sebagai
    `20k`. Kelas `100k` memiliki *precision* 97,73% karena menerima satu
    prediksi palsu dari citra `5k`.
5.  **Kelas `5k`.** Kelas ini memiliki *precision* dan *recall*
    masing-masing 98,08%. Dua citra `5k` salah diprediksi sebagai `100k`
    dan `20k`, serta kelas ini menerima dua prediksi palsu dari `10k`
    dan `50k`.
6.  **Kelas minoritas vs mayoritas.** Secara umum, kelas dengan jumlah
    data lebih banyak (`1k`, `2k`, `5k`) memiliki F1-score tinggi. Kelas
    `50k` dengan data paling sedikit tetap mencapai F1-score 97,96%,
    menunjukkan bahwa augmentasi dan transfer learning cukup membantu,
    meskipun *support* validasinya paling kecil.

------------------------------------------------------------------------

## 5.3 Confusion Matrix

*Confusion matrix* model final pada data validasi ditunjukkan pada
Gambar 5.2 dan Tabel 5.2.

![Gambar 5.2 Confusion matrix MobileNetV2 pada data
validasi](../confusion_matrix_v2.png)

*Gambar 5.2 Confusion matrix model MobileNetV2 dengan akurasi 98,99%
(sumber: `confusion_matrix_v2.png`). Baris menunjukkan label asli dan
kolom menunjukkan label prediksi.*

**Tabel 5.2 Confusion Matrix Model MobileNetV2 (Baris = Aktual, Kolom =
Prediksi)**

  Aktual  Prediksi       100k      10k        1k      20k       2k      50k        5k     Total
  ------------------ -------- -------- --------- -------- -------- -------- --------- ---------
  **100k**             **43**        0         0        0        0        0         0        43
  **10k**                   0   **81**         0        0        0        0         1        82
  **1k**                    0        0   **107**        1        0        0         0       108
  **20k**                   0        0         0   **46**        0        0         0        46
  **2k**                    0        0         0        0   **85**        0         0        85
  **50k**                   0        0         0        0        0   **24**         1        25
  **5k**                    1        0         0        1        0        0   **102**       104
  **Total**                44       81       107       48       85       24       104   **493**

*Sumber: `confusion_matrix_v2.png`; angka diagonal (benar) dicetak
tebal.*

Berdasarkan Tabel 5.2, dari 493 citra validasi terdapat 488 prediksi
benar (98,99%) dan 5 kesalahan (1,01%). Rincian kesalahan tersebut
adalah:

1.  Citra `10k` diprediksi sebagai `5k` (1 citra).
2.  Citra `1k` diprediksi sebagai `20k` (1 citra).
3.  Citra `50k` diprediksi sebagai `5k` (1 citra).
4.  Citra `5k` diprediksi sebagai `100k` (1 citra).
5.  Citra `5k` diprediksi sebagai `20k` (1 citra).

Pola kesalahan menunjukkan bahwa sebagian besar kesalahan melibatkan
kelas `5k` dan `20k`, baik sebagai kelas asal maupun kelas prediksi.
Kelas `5k` menyumbang 2 dari 5 kesalahan (40%). Hal ini dapat dikaitkan
dengan kemiripan warna dan ornamen antar nominal, serta hilangnya detail
halus akibat proses *resizing* ke 224 × 224 piksel. Selain itu, kelas
`20k` dan `100k` tidak memiliki *false negative* (semua citra asli
keduanya berhasil dikenali), tetapi keduanya menerima prediksi palsu
dari kelas lain sehingga *precision*-nya lebih rendah dibandingkan
*recall*-nya. Kelas `2k` tidak memiliki kesalahan sama sekali, sedangkan
kesalahan pada kelas `50k` (1 dari 25) dan `10k` (1 dari 82) menunjukkan
bahwa kelas dengan *support* kecil lebih sensitif terhadap satu
kesalahan.

------------------------------------------------------------------------

## 5.4 Kesimpulan Evaluasi

Berdasarkan hasil evaluasi pada 493 citra validasi, model MobileNetV2
dengan skema transfer learning dua fase mampu mengklasifikasikan nominal
uang rupiah dengan sangat baik. Kesimpulan utama dapat dirumuskan
sebagai berikut:

1.  **Capaian model:** Akurasi validasi mencapai **98,99%** dengan
    *loss* **0,0797**, *weighted average* F1-score **98,99%**, dan
    *macro average* F1-score **98,81%**. Seluruh kelas memiliki F1-score
    di atas 97%, dengan capaian tertinggi pada kelas `2k` (100%) dan
    terendah pada kelas `20k` (97,87%).
2.  **Kekuatan pendekatan:** *Transfer learning* MobileNetV2,
    *fine-tuning* sebagian layer, augmentasi data, regularisasi Dropout
    dan L2, serta *callbacks* (EarlyStopping, ReduceLROnPlateau,
    ModelCheckpoint) mampu menghasilkan model yang akurat dan cukup
    efisien untuk dijalankan di CPU.
3.  **Keterbatasan evaluasi:**
    -   Tidak tersedia test set independen; data validasi dipakai untuk
        pemantauan pelatihan sekaligus evaluasi akhir.
    -   Pembagian data tidak eksplisit *stratified*, dan kelas `50k`
        hanya memiliki 25 citra validasi.
    -   Terdapat indikasi duplikasi data (150 pasangan file bernama
        dasar sama dan 137 kelompok file identik yang melibatkan 279
        file) yang berpotensi menggelembungkan skor validasi.
    -   Dataset memiliki latar belakang yang relatif seragam sehingga
        hasil belum tentu berlaku untuk kondisi lapangan yang beragam.
4.  **Saran perbaikan:** (a) membersihkan data duplikat sebelum
    pembagian dataset; (b) menggunakan *stratified split* atau *k-fold
    cross-validation* serta menyediakan test set independen; (c)
    menambah data nyata dengan variasi latar belakang, pencahayaan,
    sudut, dan lipatan; (d) mempertimbangkan augmentasi yang lebih
    beragam (misalnya rotasi penuh, *perspective transform*, atau
    *cutout*) dan strategi penanganan ketidakseimbangan kelas seperti
    *class weighting*; serta (e) menguji model pada data di luar dataset
    sebelum digunakan secara luas.

------------------------------------------------------------------------

## 5.5 Uji Dunia Nyata

Pengujian dunia nyata dilakukan terhadap aplikasi yang sedang berjalan
di `http://localhost:3000`. Sebelum pengujian, status model dipastikan
melalui endpoint `/api/health` dengan hasil
`{"status":"ready","model":"model_v2.keras"}`. Pengujian dilakukan pada
28 Desember 2026 menggunakan 14 citra uji, yaitu dua citra per kelas
yang dipilih secara deterministik dari folder `Uang Baru` (citra pertama
dan citra di posisi tengah setelah pengelompokan nama dasar file, untuk
menghindari pasangan duplikat `.jpg`/`.png`). Setiap citra dikirim ke
endpoint `POST /api/predict` dengan format *multipart/form-data*, lalu
prediksi, skor keyakinan, dan waktu respons dicatat.

**Tabel 5.3 Hasil Uji Dunia Nyata Melalui API Aplikasi**

  -----------------------------------------------------------------------------------------------------------------------
           No Aktual   Nama File                                          Prediksi     Confidence       Waktu Status
                                                                                                      Respons 
                                                                                                         (ms) 
  ----------- -------- -------------------------------------------------- ---------- ------------ ----------- -----------
            1 100k     `UANG RUPOAH 100K  (1).jpeg`                       100k            100,00%     5.331,8 Benar

            2 100k     `UANG RUPOAH 100K  (200).jpeg`                     20k              85,64%     4.915,7 **Salah**

            3 10k      `003229DA-E6B4-48E1-A10C-8173D790B144.jpg`         10k              99,95%     4.899,3 Benar

            4 10k      `IMG_20261227_150407.jpg`                          10k              99,99%     4.897,1 Benar

            5 1k       `09BFF72C-18E5-4707-89E0-650F2CA898BF.jpg`         1k               99,79%     4.884,7 Benar

            6 1k       `WhatsApp Image 2023-03-04 at 22.02.04 (2).jpeg`   1k               99,86%     4.943,1 Benar

            7 20k      `20261227_144109.jpg`                              20k             100,00%     5.625,2 Benar

            8 20k      `UANG RUPIAH 20K  (17).jpeg`                       20k             100,00%     4.854,2 Benar

            9 2k       `IMG20261225231835.jpg`                            2k               99,85%     5.003,6 Benar

           10 2k       `IMG20261226000454.jpg`                            2k              100,00%     4.889,8 Benar

           11 50k      `UANG RUPIAH 50K (1).jpeg`                         50k             100,00%     4.937,8 Benar

           12 50k      `UANG RUPIAH 50K (21).jpeg`                        50k              99,48%     5.357,7 Benar

           13 5k       `IMG20261227125927.jpg`                            5k              100,00%     4.706,1 Benar

           14 5k       `IMG20261227132155.jpg`                            5k               99,91%     4.679,7 Benar
  -----------------------------------------------------------------------------------------------------------------------

*Sumber: pengujian langsung terhadap `POST /api/predict` pada 28
Desember 2026.*

Ringkasan hasil pengujian:

-   **Akurasi uji:** 13 dari 14 citra benar, atau **92,86%**.
-   **Rata-rata confidence:** 98,89% untuk seluruh 14 prediksi;
    rata-rata confidence pada 13 prediksi benar adalah 99,91%.
-   **Waktu respons:** rata-rata **4.994,7 ms** (sekitar 5 detik),
    tercepat 4.679,7 ms, terlama 5.625,2 ms. Waktu ini mencakup unggah
    berkas, normalisasi gambar dengan Sharp, antrean *worker* Python,
    dan inferensi model di CPU.
-   **Kesalahan:** satu citra `100k` dengan nama
    `UANG RUPOAH 100K  (200).jpeg` diprediksi sebagai `20k` dengan
    confidence 85,64%. Secara visual, citra tersebut diambil dalam
    posisi terbalik, miring, terlipat/bergelombang, dan sebagian area
    tampak lebih gelap sehingga bentuk serta ornamen uang tidak tampil
    utuh. Kondisi ini berbeda dari citra latih yang umumnya tegak dan
    rapi, sehingga menjadi contoh kegagalan model pada variasi kondisi
    nyata.

Selain pengujian prediksi, dilakukan pula pengujian fungsional berikut:

-   **Validasi format berkas:** pengiriman berkas teks (`salah.txt`) ke
    `/api/predict` menghasilkan HTTP 400 dengan pesan
    `"Format gambar harus JPG, PNG, atau WebP"` dalam 19,7 ms.
-   **Permintaan tanpa berkas:** `POST /api/predict` tanpa berkas
    menghasilkan HTTP 400 dengan pesan `"Gambar belum dipilih"`.
-   **Endpoint kurs:** `GET /api/rate` mengembalikan `status: success`,
    `currency: USD`, `idrPerUsd: 18438.856165`, `source: live` dalam
    864,3 ms. Dengan kurs tersebut, nominal `Rp 100.000` setara sekitar
    **US\$5,42**.
-   **Halaman utama:** `GET /` mengembalikan HTTP 200; halaman memuat
    kontrol unggah (`imageUpload`) dan tombol scan (`scanButton`), serta
    tidak lagi memuat elemen kamera/video.

**Keterbatasan uji dunia nyata.** Meskipun pengujian dilakukan melalui
aplikasi yang berjalan, seluruh citra uji berasal dari dataset yang sama
dan sebagian besar berlatar belakang seragam. Oleh karena itu, angka
akurasi uji 92,86% belum mewakili performa pada kondisi lapangan yang
sebenarnya. Selain itu, jumlah sampel uji hanya 14 citra dan pengujian
antarmuka pengguna (UI) baru diverifikasi secara statis melalui halaman
HTML serta pengujian API, belum melalui pengujian browser otomatis.
Penurunan akurasi dari 98,99% (validasi) menjadi 92,86% (uji 14 citra)
menunjukkan bahwa variasi kualitas foto nyata---seperti orientasi
terbalik, lipatan, dan pencahayaan---tetap menjadi tantangan utama
model.

------------------------------------------------------------------------

# BAB VI --- DEPLOYMENT

## 6.1 Tujuan Deployment

Deployment bertujuan membawa model klasifikasi nominal uang rupiah ke
pengguna akhir dalam bentuk aplikasi web yang mudah diakses melalui
penjelajah (*browser*), tanpa mengharuskan pengguna memasang Python,
TensorFlow, atau pustaka lain secara langsung. Tujuan spesifik
deployment adalah:

1.  **Menyediakan antarmuka pengguna yang sederhana.** Pengguna cukup
    mengunggah citra uang rupiah lalu menekan tombol scan untuk
    memperoleh hasil nominal.
2.  **Menghubungkan model ke layanan web.** Model `model_v2.keras`
    dijalankan oleh *worker* Python yang melayani permintaan prediksi
    dari server Node.js.
3.  **Melakukan preprocessing yang konsisten.** Citra yang diunggah
    dinormalisasi terlebih dahulu (rotasi EXIF, konversi RGB, *resize*
    224 × 224, latar putih) agar sesuai dengan distribusi input model.
4.  **Memberikan informasi hasil yang lengkap.** Selain nominal,
    aplikasi menampilkan tingkat keyakinan, badge interpretasi hasil,
    riwayat pemindaian terakhir, dan perkiraan nilai dalam Dolar AS
    (USD).
5.  **Menjaga keandalan layanan.** Aplikasi menangani kondisi model
    belum siap, format berkas tidak didukung, berkas kosong, serta
    kegagalan pengambilan kurs dengan pesan kesalahan yang jelas.

## 6.2 Platform Yang Digunakan

Aplikasi dijalankan pada komputer lokal dengan sistem operasi Windows
dan dapat diakses melalui `http://localhost:3000`. Platform dan komponen
yang digunakan dirangkum pada Tabel 6.1.

**Tabel 6.1 Komponen Platform Deployment**

  -----------------------------------------------------------------------
  Komponen                Teknologi / Versi       Peran
  ----------------------- ----------------------- -----------------------
  Runtime backend         Node.js v24.14.1        Menjalankan server web

  Framework web           Express 5.3.0           Menyajikan berkas
                                                  statis dan REST API

  Unggah berkas           Multer 2.5.0 (memory    Menerima berkas gambar
                          storage)                maks. 10 MB; filter
                                                  JPG/PNG/WebP

  Pengolahan citra        Sharp 0.34.5            Rotasi EXIF, *resize*
                                                  224 × 224 (fit contain,
                                                  latar putih), konversi
                                                  JPEG kualitas 92

  Runtime inferensi       Python 3.12.10          Menjalankan *worker*
                                                  inferensi

  Framework ML            TensorFlow 2.22.1,      Memuat `model_v2.keras`
                          NumPy, Pillow           dan memprediksi kelas

  Model                   `model_v2.keras`        Klasifikasi 7 nominal
                          (MobileNetV2 +          rupiah
                          preprocessing ter-bake) 

  Daftar kelas            `class_names.json`      Urutan kelas output
                                                  model

  Frontend                HTML, CSS, JavaScript   Antarmuka pengguna di
                          (vanilla)               folder `public/`

  Penyimpanan riwayat     `localStorage` (kunci   Menyimpan maksimal 5
                          `rupiahHistory`)        riwayat pemindaian

  Kurs USD                `open.er-api.com`       Kurs live IDR→USD,
                          melalui `/api/rate`     cache 1 jam, fallback
                                                  Rp 18.400/USD

  Sistem operasi          Windows                 Lingkungan pengembangan
                                                  dan eksekusi lokal

  Port layanan            3000 (dapat diubah via  Port HTTP aplikasi
                          `process.env.PORT`)     
  -----------------------------------------------------------------------

*Sumber: `package.json`, `backend/server.js`,
`backend/inference_worker.py`, `public/app.js`.*

Arsitektur deployment dapat dijelaskan sebagai berikut:

1.  **Frontend (`public/`).** Halaman `index.html` dimuat oleh Express.
    Berkas `app.js` menangani pemilihan berkas, *drag-and-drop*,
    pratinjau gambar, pengiriman permintaan prediksi, penampilan hasil,
    penyimpanan riwayat di `localStorage`, serta pengambilan kurs USD.
2.  **Server Express (`backend/server.js`).**
    -   `GET /` menyajikan berkas statis dari folder `public/`.
    -   `GET /api/health` mengembalikan status kesiapan *worker* model
        (`ready` atau `loading`).
    -   `POST /api/predict` menerima berkas gambar melalui Multer,
        memvalidasi tipe berkas (JPG, PNG, WebP) dan ukuran (maks. 10
        MB), mengolah gambar dengan Sharp ke ukuran 224 × 224, lalu
        mengirim path sementara ke *worker* Python melalui `stdin`.
    -   `GET /api/rate` mengambil kurs IDR terhadap USD dari
        `open.er-api.com`, menyimpannya di cache selama 1 jam, dan
        menyediakan kurs fallback jika layanan kurs gagal diakses.
3.  **Worker Python (`backend/inference_worker.py`).** Saat server
    dimulai, *worker* dimuat sebagai proses anak, membaca
    `model_v2.keras` dan `class_names.json`, lalu mengirim pesan
    `{"status":"ready"}` ke *stdout*. Untuk setiap path gambar, *worker*
    membuka gambar dengan Pillow, menerapkan `exif_transpose`,
    mengonversi ke RGB, melakukan *resize* 224 × 224 dengan interpolasi
    bilinear, mengubah ke array `float32`, menjalankan `model.predict`,
    dan mengembalikan JSON berisi nominal, confidence,
    confidencePercent, dan probabilitas tiap kelas.
4.  **Komunikasi dan pembersihan.** Server menulis path gambar sementara
    ke `stdin` *worker* dan menunggu balasan berupa JSON. Berkas
    sementara dihapus setelah inferensi selesai, baik pada kondisi
    berhasil maupun gagal. Batas waktu inferensi ditetapkan 60 detik.

Secara ringkas, alur data adalah:

    Browser → POST /api/predict (multipart) → Express + Multer → Sharp (224×224)
    → file sementara → Python worker (TensorFlow) → JSON prediksi → Browser

**Catatan deployment publik.** Repositori ini saat ini hanya menjalankan
aplikasi secara lokal. Untuk akses publik, aplikasi membutuhkan hosting
yang mendukung runtime Node.js dan Python dalam satu lingkungan
(misalnya VPS/cloud VM atau container) atau pemisahan layanan model ke
server terpisah, serta penyesuaian konfigurasi port dan variabel
lingkungan. Hal ini belum dilakukan pada proyek ini.

## 6.3 Link Akses Aplikasi

Aplikasi dapat diakses secara lokal pada alamat:

-   **Aplikasi web:** `http://localhost:3000`
-   **Health check:** `http://localhost:3000/api/health`
-   **Endpoint prediksi:** `POST http://localhost:3000/api/predict`
    (form field `image`)
-   **Endpoint kurs:** `GET http://localhost:3000/api/rate`

Langkah menjalankan aplikasi dari folder proyek:

1.  Pastikan Node.js, Python, dan dependensi Python (TensorFlow, NumPy,
    Pillow) telah terpasang.
2.  Jalankan `npm install` untuk memasang dependensi Node.js.
3.  Jalankan `npm start` (atau `npm run dev`), yang setara dengan
    `node backend/server.js`.
4.  Tunggu hingga log menampilkan `Model inference worker ready` atau
    endpoint `/api/health` mengembalikan `{"status":"ready", ...}`.
5.  Buka `http://localhost:3000` di browser.

**Link akses publik:** `[ISI LINK PUBLIK JIKA SUDAH DI-DEPLOY]`

> Alamat `http://localhost:3000` hanya dapat diakses dari komputer yang
> menjalankan server. Jika aplikasi telah dipublikasikan (misalnya
> melalui VPS, Railway, Render, atau layanan lain), ganti penanda di
> atas dengan URL publik yang sesuai.

## 6.4 Alur Penggunaan Oleh Pengguna

Alur penggunaan aplikasi oleh pengguna akhir adalah sebagai berikut:

1.  **Membuka aplikasi.** Pengguna membuka `http://localhost:3000` di
    browser. Halaman menampilkan panel **SCANNER UANG** dengan area
    unggah dan panel **HASIL PEMERIKSAAN** yang masih kosong.
2.  **Mengunggah gambar.** Pengguna menekan tombol **Unggah Gambar**
    untuk memilih berkas atau menyeret dan melepas (*drag-and-drop*)
    berkas gambar ke area unggah. Format yang diterima adalah JPG, PNG,
    atau WebP dengan ukuran maksimal 10 MB. Jika format tidak sesuai,
    muncul notifikasi `"Format gambar harus JPG, PNG, atau WebP"`.
3.  **Pratinjau gambar.** Setelah berkas valid dipilih, gambar
    ditampilkan pada area pratinjau dan tombol **SCAN SEKARANG** menjadi
    aktif.
4.  **Menjalankan scan.** Pengguna menekan **SCAN SEKARANG**. Tombol
    dinonaktifkan sementara dan panel hasil menampilkan indikator proses
    `"Sedang menganalisis citra..."`.
5.  **Melihat hasil.** Setelah server selesai memproses, panel hasil
    menampilkan:
    -   Nominal yang terdeteksi, misalnya **Rp 100.000**;
    -   Perkiraan nilai dalam Dolar AS, misalnya **≈ \$5.42**, beserta
        catatan kurs **Perkiraan kurs: Rp 18.439 = \$1**;
    -   **Tingkat keyakinan** dalam persen beserta bilah progres;
    -   Badge **"Hasil cukup yakin"** jika confidence ≥ 80%, atau
        **"Perlu pemeriksaan ulang"** jika confidence \< 80%.
6.  **Riwayat pemindaian.** Setiap hasil berhasil ditambahkan ke bagian
    **Riwayat terakhir** (maksimal 5 entri) dan disimpan di
    `localStorage` browser. Pengguna dapat menghapus riwayat dengan
    menekan tombol **Hapus**.
7.  **Penanganan kesalahan.** Jika model masih dimuat, server
    mengembalikan pesan
    `"Model sedang dimuat. Coba lagi beberapa detik."`; jika tidak ada
    gambar yang dipilih, muncul `"Unggah gambar terlebih dahulu"`; jika
    terjadi kegagalan jaringan atau server, panel hasil menampilkan
    pesan kegagalan dan notifikasi toast.

Diagram alur penggunaan:

``` mermaid
flowchart TD
    A[Buka aplikasi di browser] --> B[Unggah atau seret gambar JPG/PNG/WebP]
    B --> C{Format valid?}
    C -- Tidak --> D[Toast: format harus JPG, PNG, atau WebP]
    C -- Ya --> E[Pratinjau gambar & tombol SCAN aktif]
    E --> F[Klik SCAN SEKARANG]
    F --> G[Server preprocessing + inferensi model]
    G --> H[Hasil: nominal, perkiraan USD, confidence, badge]
    H --> I[Riwayat 5 terakhir disimpan di localStorage]
    I --> J[Selesai / unggah gambar lain]
```

**Perubahan fitur terbaru.** Fitur **scan kamera** (tombol *Buka
Kamera*, elemen `<video>`, dan pengambilan gambar melalui kamera) telah
dihapus dari aplikasi. Dengan demikian, satu-satunya cara memasukkan
citra adalah melalui unggah berkas atau *drag-and-drop*. Halaman utama
tidak lagi memuat elemen kamera/video, dan alur penggunaan di atas
sepenuhnya menggunakan mekanisme unggah gambar.

**Contoh perhitungan konversi USD.** Pada saat pengujian,
`GET /api/rate` mengembalikan kurs `idrPerUsd = 18438,856165`. Untuk
nominal terdeteksi Rp 100.000, nilai Dolar AS dihitung sebagai:

$$\text{USD} = \frac{100.000}{18.438,856165} \approx 5{,}42$$

Nilai tersebut ditampilkan pada antarmuka sebagai `≈ $5.42`.

------------------------------------------------------------------------

# Catatan untuk Penulis

1.  **Link deployment publik belum tersedia.** Bagian 6.3 masih memuat
    penanda `[ISI LINK PUBLIK JIKA SUDAH DI-DEPLOY]`. Isi dengan URL
    publik bila aplikasi sudah di-deploy, atau pertahankan penjelasan
    akses lokal `http://localhost:3000` jika laporan hanya mencakup
    deployment lokal.
2.  **Tangkapan layar antarmuka belum disertakan.** Repositori tidak
    memuat berkas screenshot UI. Disarankan menambahkan tangkapan layar
    halaman utama, hasil prediksi, dan riwayat pada Bab VI (misalnya
    Gambar 6.1--6.3), lalu merujuknya di Subbab 6.4.
3.  **Sitasi ilmiah.** Teks ini belum memuat daftar pustaka. Tambahkan
    sitasi yang benar-benar relevan, misalnya untuk MobileNetV2 (Sandler
    dkk., 2018) dan konsep *transfer learning*, lalu ganti penanda
    `[SITASI DIPERLUKAN]` pada Subbab 4.1.1.
4.  **Identitas dan format institusi.** Nama penulis, NIM, program
    studi, universitas, dosen pembimbing, serta format penomoran
    bab/tabel/gambar belum dimasukkan karena tidak tersedia di
    repositori. Sesuaikan dengan pedoman penulisan institusi.
5.  **Data yang perlu dikonfirmasi:**
    -   Tanggal dan lingkungan pengujian dunia nyata (Tabel 5.3)
        tercatat pada 28 Desember 2026; sesuaikan bila laporan
        menggunakan tanggal lain.
    -   Temuan duplikasi data (150 pasangan nama dasar sama dan 137
        kelompok file identik yang melibatkan 279 file) merupakan hasil
        pemeriksaan langsung terhadap folder `Uang Baru`; pertimbangkan
        apakah akan ditindaklanjuti dengan pembersihan dataset sebelum
        pelatihan ulang.
6.  **Ketidakkonsistenan sumber:** Berkas `data_preprocessing.ipynb`
    memuat narasi yang menyebut kelas `2k` hanya memiliki 75 gambar
    (5,85%), sedangkan output aktual `data_understanding.ipynb`
    menunjukkan `2k` berjumlah 372 gambar dan kelas terkecil adalah
    `50k` (171 gambar). Laporan ini menggunakan angka aktual dari
    `data_understanding.ipynb`.
7.  **Berkas yang dihasilkan:** `laporan/BAB_IV_V_VI.md` (dokumen ini).
    Gambar yang dirujuk: `training_history_v2.png` dan
    `confusion_matrix_v2.png` (path relatif `../` dari folder
    `laporan/`).

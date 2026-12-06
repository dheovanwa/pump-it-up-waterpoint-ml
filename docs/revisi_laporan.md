# Lembar Revisi Laporan Assignment I (`COMP8079041`)

Dokumen ini merupakan panduan revisi faktual untuk memperbarui laporan **Assignment I** di Google Docs agar selaras dengan seluruh perbaikan kode (`src/preprocessing.py`), eksekusi ulang notebook (`notebooks/01_eda_and_preprocessing.ipynb`), temuan audit bahasa (EYD V), serta verifikasi dokumentasi resmi pustaka.

> **Catatan Integritas Akademik:** Seluruh bagian yang berisi interpretasi EDA, alasan pemilihan teknik *preprocessing*, maupun alasan pemilihan model ditandai **`[DITULIS MAHASISWA]`** dan hanya menyediakan daftar fakta, angka, atau sifat umum dari literatur.

---

## 1. Revisi Bab 1 (Pendahuluan)

### 1.1 Subbab 1.1: Latar Belakang Masalah
- **Lokasi:** Bab 1.1 (setelah paragraf konteks Tanzania / sebelum atau sebagai bagian perumusan masalah bisnis)
- **Teks Lama:** Narasi umum mengenai urgensi pemantauan keandalan infrastruktur dan klasifikasi multikelas (*functional*, *functional needs repair*, *non functional*).
- **Teks Baru / Daftar Fakta (`[DITULIS MAHASISWA]`):**
  `[DITULIS MAHASISWA]`: Rumusan masalah bisnis (siapa pengguna akhir hasil prediksi, jenis kesalahan prediksi yang paling mahal secara operasional/biaya, serta target evaluasi yang terukur).
  - **Fakta pendukung yang dapat dikutip:**
    - Statistik Bank Dunia (Joseph et al., 2019): sekitar `29%` titik air di Tanzania tidak berfungsi dan sekitar `20%` mengalami kerusakan pada tahun pertama operasi.
    - Proporsi kelas pada `59.363` baris pasca-deduplikasi K2: *functional* sebanyak `32.236` (`54,30%`), *non functional* sebanyak `22.813` (`38,43%`), dan *functional needs repair* sebanyak `4.314` (`7,27%`).
    - *Baseline* tebak kelas mayoritas (`DummyClassifier(strategy="most_frequent")`): akurasi `54,30%` pada himpunan penuh (`54,31%` pada *testing data* `X_test`) dan `Macro-F1 = 0,2346`.
- **Alasan Perubahan:** Mengaitkan latar belakang teknis dengan kebutuhan bisnis terukur tanpa AI menyusun argumen/prioritas bisnis mahasiswa.

### 1.2 Subbab 1.2: Tujuan dan Ruang Lingkup
- **Lokasi:** Bab 1.2 (Paragraf 1, kalimat kedua)
- **Teks Lama:** `"Selaras dengan ketentuan mata kuliah COMP8079041 – Applied Machine Learning, ruang lingkup Assignment I dibatasi pada pemahaman data dan rekayasa pra-pemrosesan tanpa melakukan pelatihan model machine learning."`
- **Teks Baru:** `"Berdasarkan pembagian fokus pada Struktur Penilaian mata kuliah COMP8079041 – Applied Machine Learning, Assignment I memfokuskan keluaran pada pemahaman data, rekayasa pra-pemrosesan, serta rancangan kandidat model tanpa pelatihan model."`
- **Alasan Perubahan:** Menyampaikan batasan ruang lingkup secara faktual merujuk pada pembagian tahapan Assignment I dan Assignment II pada Struktur Penilaian.

---

## 2. Revisi Bab 2.1 (Deskripsi dan Eksplorasi Data)

### 2.1 Subbab 2.1.1: Sumber Data dan Audit Duplikasi (K2)
- **Lokasi:** Bab 2.1.1 (Paragraf 1 dan Paragraf 2 pasca-Tabel 2.1)
- **Teks Lama:** Mencantumkan tautan Kaggle saja dan menyatakan `"terdapat 0 baris duplikat dan 0 duplikasi pada nilai id"` untuk `59.400` baris.
- **Teks Baru:**
  1. Pertahankan tautan repositori unduhan Kaggle (`https://www.kaggle.com/datasets/kingabzpro/drivendata-pump-it-up`) dan tambahkan URL halaman resmi kompetisi DrivenData (`https://www.drivendata.org/competitions/7/pump-it-up-data-mining-the-water-table/`) (DrivenData, n.d.).
  2. Pada paragraf pasca-Tabel 2.1, perjelas bahwa pemeriksaan duplikasi baris utuh memang `0`, namun audit duplikat berbasis fitur tanpa kolom `id` menemukan `35` kelompok duplikat (`72` baris): `34` kelompok berlabel identik (`36` baris duplikat) dan `1` kelompok berlabel konflik (`id=58343` berlabel *functional needs repair* vs `id=498` berlabel *functional*). Sesuai keputusan K2, seluruh `37` baris duplikat berlebih dihapus sebelum pemisahan data dengan mempertahankan kemunculan pertama, menghasilkan `59.363` baris bersih.
- **Alasan Perubahan:** Menyertakan sumber primer kompetisi DrivenData serta mendokumentasikan temuan dan penanganan duplikat fitur (K2).

### 2.2 Tabel 2.2: *Explicit* vs. *Disguised Missing Values*
- **Lokasi:** Bab 2.1.3, Tabel 2.2 (seluruh angka pasca-K2 + label `amount_tsh == 0` dan `population == 0`)
- **Teks Lama:** Menghitung persentase terhadap `59.400` baris dan melabeli `amount_tsh == 0` (`41.639`) serta `population == 0` (`21.381`) sebagai nilai tidak tercatat tanpa fitur penanda.
- **Teks Baru:** Perbarui seluruh angka sesuai Tabel 2 di [docs/angka_terbaru.md](./angka_terbaru.md) (basis `59.363` baris), serta ubah keterangan baris terkait menjadi:
  - `amount_tsh == 0`: `"Nilai nol dipertahankan sebagai nilai valid + fitur biner amount_tsh_is_zero (K3)"` (`41.602` baris, `70,08%`).
  - `population == 0`: `"Nilai nol dipertahankan sebagai nilai valid + fitur biner population_is_zero (K3)"` (`21.344` baris, `35,96%`).
- **Alasan Perubahan:** Menyelaraskan Tabel 2.2 dengan himpunan data pasca-K2 (`59.363` baris) dan keputusan K3.

### 2.3 Subbab 2.1.4 Poin B.5: Peta Geospasial & Tingkat Kegagalan per Region
- **Lokasi:** Bab 2.1.4 poin B.5 (setelah Gambar 2.4)
- **Teks Lama:** Menyebutkan `57.588` titik koordinat valid dan paragraf interpretasi klaster regional.
- **Teks Baru / Daftar Fakta:**
  1. Perbarui jumlah titik koordinat valid menjadi `57.587` titik (`97,01%` dari `59.363` baris).
  2. Tambahkan tabel lima region dengan persentase *non functional* tertinggi (dari `21` region):
     - `Lindi`: `1.546` pompa, `64,23%` *non functional*, `6,02%` *needs repair*, `29,75%` *functional*
     - `Mtwara`: `1.730` pompa, `62,43%` *non functional*, `7,28%` *needs repair*, `30,29%` *functional*
     - `Tabora`: `1.959` pompa, `54,42%` *non functional*, `2,30%` *needs repair*, `43,29%` *functional*
     - `Rukwa`: `1.808` pompa, `53,43%` *non functional*, `7,47%` *needs repair*, `39,10%` *functional*
     - `Mara`: `1.969` pompa, `51,96%` *non functional*, `3,05%` *needs repair*, `45,00%` *functional*
  3. `[DITULIS MAHASISWA]`: Insight ketimpangan tingkat kegagalan antar-region (misalnya perbandingan lima region teratas terhadap region dengan tingkat *functional* tertinggi seperti `Iringa` `78,22%` *functional* / `19,46%` *non functional*).
- **Alasan Perubahan:** Menyajikan bukti kuantitatif disparitas kegagalan per region sesuai Fase 2.2 dan menjaga integritas analisis mahasiswa.

### 2.4 Subbab 2.1.4 Poin B.6: Matriks Spearman & *Bias-Corrected Cramér's V*
- **Lokasi:** Bab 2.1.4 poin B.6 dan Gambar 2.5
- **Teks Lama:** Satu gambar gabungan (`Gambar 2.5`) dan paragraf interpretasi asosiasi fitur.
- **Teks Baru / Daftar Fakta:**
  1. Ganti Gambar 2.5 dengan dua gambar terpisah resolusi `200 dpi` agar label dan anotasi 2 desimal terbaca jelas: `reports/figures/gambar_2_5a.png` (Korelasi Spearman numerik bersih) dan `reports/figures/gambar_2_5b.png` (*Bias-Corrected Cramér's V* fitur kategorikal inti).
  2. `[DITULIS MAHASISWA]`: Insight matriks korelasi Spearman.
     - **Fakta 5 pasangan dengan `|rho|` terbesar:**
       1. `gps_height` dan `longitude`: `rho = -0,6343` (`|rho| = 0,6343`)
       2. `longitude` dan `population`: `rho = 0,3548` (`|rho| = 0,3548`)
       3. `amount_tsh` dan `population`: `rho = 0,3423` (`|rho| = 0,3423`)
       4. `longitude` dan `latitude`: `rho = -0,2997` (`|rho| = 0,2997`)
       5. `gps_height` dan `latitude`: `rho = 0,2573` (`|rho| = 0,2573`)
- **Alasan Perubahan:** Memperbaiki keterbacaan visual Gambar 2.5 serta menyerahkan interpretasi Spearman kepada mahasiswa.

### 2.5 Subbab 2.1.4 Poin B.7 (Baru): Eksplorasi Temporal (`year_recorded` & `month_recorded`)
- **Lokasi:** Bab 2.1.4 setelah poin B.6
- **Teks Lama:** Belum ada sub-bagian B.7.
- **Teks Baru / Daftar Fakta:**
  1. Sisipkan `reports/figures/gambar_2_8.png` (`200 dpi`) sebagai `Gambar 2.8`.
  2. **Fakta distribusi tahun pencatatan (`year_recorded`):** `2002` (`1` pompa, `100,00%` *functional*), `2004` (`30` pompa, `33,33%` *functional*, `63,33%` *non functional*), `2011` (`28.661` pompa, `56,56%` *functional*, `6,32%` *needs repair*, `37,12%` *non functional*), `2012` (`6.411` pompa, `48,67%` *functional*, `5,63%` *needs repair*, `45,70%` *non functional*), `2013` (`24.260` pompa, `53,15%` *functional*, `8,82%` *needs repair*, `38,03%` *non functional*).
  3. **Fakta distribusi bulan (`month_recorded`):** Puncak pencatatan pada kuartal pertama (`Januari` `6.350`, `Februari` `12.395`, `Maret` `17.936`), lalu `Juli` (`6.917`) dan `Oktober` (`5.454`), sedangkan `Mei`, `Juni`, dan `September` masing-masing di bawah `350` baris.
  4. `[DITULIS MAHASISWA]`: Interpretasi pola pencatatan temporal dan pergeseran proporsi `status_group` antar-tahun.
- **Alasan Perubahan:** Melengkapi EDA dimensi waktu sebelum ekstraksi `year_recorded` dan `month_recorded` di Bab 2.2.

---

## 3. Revisi Bab 2.2 (Pra-pemrosesan Data)

### 3.1 Gambar 2.6: Diagram Alur *Pipeline* (`src/preprocessing.py`)
- **Lokasi:** Bab 2.2, Gambar 2.6
- **Teks Lama:** Diagram lama dimulai langsung dari `59.400` baris ke *stratified split* dan memakai `SMOTE` biasa pada matriks `149` fitur.
- **Teks Baru:** Tambahkan langkah **"Cek & Hapus Duplikat Fitur (K2: 59.400 ke 59.363)"** sebelum *stratified split*, cabang **`flags` (K3/K4: 5 fitur)**, `region_district` (K5), keluaran `266` fitur, serta cabang **SMOTENC (`make_smotenc_train`)** pasca-penskalaan numerik dan sebelum penyandian kategori.

Kode **Mermaid** pembaruan Gambar 2.6:

```mermaid
flowchart TD
    A(["Mulai: Dataset Gabungan (59.400 baris)"]) --> B["Audit & Hapus Duplikat Fitur excl. id (K2): 59.363 baris"]
    B --> C["Stratified Split 70/15/15 (random_state=42)"]
    C --> D["Train: 41.554"]
    C --> E["Val: 8.904 & Test: 8.905 (Untouched)"]
    D --> F["WaterPumpCleaner: Flag K3/K4 (5 fitur) + region_district (K5)"]
    F --> G["Ganti Zero Terselubung + Imputasi Median Hierarkis (Train-fit)"]
    G --> H["ColumnTransformer 5 Cabang (266 fitur float32)"]
    G --> I["make_smotenc_train: SMOTENC pada Numerik Terskala + Kategori Mentah"]
    I --> J["Encode Kategori SMOTENC dengan Encoder Train (0% Pecahan)"]
    H --> K[("X_train / X_val / X_test (266 fitur)")]
    J --> L[("X_train_smotenc (67.695 x 266)")]
    K --> M(["Selesai: Artefak data/processed/"])
    L --> M
```

### 3.2 Penjelasan Konsep Singkat (Tambahan Faktual di Bab 2.2 / Bab 2.1.4)
Tambahkan definisi ringkas 1–2 kalimat pada masing-masing teknik berikut:
1. ***Stratified Split*:** Pembagian data menjadi subset latih, validasi, dan uji dengan mempertahankan proporsi kelas target `status_group` yang identik di setiap subset.
2. **Imputasi Median:** Pengisian nilai hilang menggunakan nilai tengah (kuartil ke-2) distribusi *training data* agar tahan terhadap *outlier* ekstrem.
3. **`RobustScaler`:** Penskalaan fitur menggunakan median dan rentang kuartil dengan rumus `(x - median) / IQR`, di mana `IQR = Q3 - Q1`, sehingga tidak terdistorsi oleh pencilan.
4. ***Frequency Encoding*:** Penyandian kategori berkardinalitas tinggi menjadi proporsi kemunculan relatifnya pada *training data*, dengan kategori baru (*unseen*) dipetakan ke `0,0`.
5. ***One-Hot Encoding*:** Transformasi setiap nilai kategori unik menjadi kolom indikator biner `{0, 1}` yang saling eksklusif.
6. **SMOTE & SMOTENC:** SMOTE mensintesis sampel minoritas melalui interpolasi linear antara sebuah titik dan `k` tetangga terdekatnya (`x_new = x_i + lambda * (x_nn - x_i)`, `lambda` pada `[0, 1]`). SMOTENC memperluasnya ke data campuran numerik-kategorikal dengan menentukan nilai fitur kategorikal sampel sintetik dari modus tetangga terdekat; penskalaan fitur numerik dilakukan terlebih dahulu karena SMOTENC menghitung jarak Euclidean antartetangga.
7. ***Bias-Corrected Cramér's V* (Bergsma, 2013):** Ukuran kekuatan asosiasi dua variabel kategorikal pada rentang `[0, 1]` yang mengoreksi bias positif statistik chi-kuadrat pada tabel kontingensi berukuran besar atau sampel terbatas.

### 3.3 Pembaruan Langkah 1–8 dan Tabel 2.4, 2.5, 2.6, 2.7
- **Tabel 2.4 (*Stratified Split*):** Perbarui ke `41.554` (*Training*), `8.904` (*Validation*), `8.905` (*Testing*) sesuai [docs/angka_terbaru.md](./angka_terbaru.md).
- **Langkah 2 & Tabel 2.5 (*Column Pruning*):** Tambahkan keterangan bahwa `district_code` dipertahankan sementara di dalam `WaterPumpCleaner` untuk pengelompokan imputasi median `(region, district_code)`, lalu dilepas setelah membentuk fitur komposit `region_district = region + "_" + district_code` (K5).
- **Langkah 3 (K4 + Bukti IQR Hierarkis):**
  - Deskripsi faktual: Sebelum nilai nol terselubung diubah menjadi `NaN` dan diimputasi, `WaterPumpCleaner` menghitung tiga fitur indikator biner `float64`: `construction_year_missing`, `gps_height_missing`, dan `gps_coord_missing`.
  - **Fakta angka IQR dalam grup `(region, district_code)` vs IQR global pada `X_train` (`41.554` baris):**
    - `gps_height`: IQR global = `1.104,0`, median IQR dalam grup (`88` grup valid `n >= 2`) = `144,88` (turun `86,88%`), rata-rata IQR dalam grup = `210,80`.
    - `construction_year`: IQR global = `21,0`, median IQR dalam grup (`86` grup valid `n >= 2`) = `14,00` (turun `33,33%`), rata-rata IQR dalam grup = `15,68`.
  - `[DITULIS MAHASISWA]`: Kesimpulan apakah imputasi hierarkis berbasis `(region, district_code)` layak berdasarkan penurunan variabilitas IQR tersebut.
- **Langkah 5 (K3 + Diagnostik IQR + Gambar 2.7):**
  - Perbarui angka IQR pada `X_train`: `amount_tsh` (`Q1=0,0`, `Q3=20,0`, batas atas `50,0`, `7.804` baris / `18,78%` di atas batas); `population` (`Q1=0,0`, `Q3=214,0`, batas atas `535,0`, `3.056` baris / `7,35%` di atas batas).
  - Tambahkan fakta bahwa transformasi `log1p` tidak menghilangkan lonjakan pada nilai nol karena `log1p(0) = 0`, sehingga nilai nol pada `amount_tsh` (`70,08%` pada penuh; `70,1%` pada `X_train`) dan `population` (`35,96%` pada penuh; `35,8%` pada `X_train`) dipertahankan bersama dua indikator biner `amount_tsh_is_zero` dan `population_is_zero` (K3).
  - Ganti Gambar 2.7 dengan `reports/figures/gambar_2_7.png` (`200 dpi`, sumbu-x Raw terformat ribuan dan rotasi 30 derajat, dilengkapi anotasi persentase nol di setiap panel).
- **Langkah 6 & Tabel 2.6 (`ColumnTransformer`):**
  - Perbarui total fitur keluaran dari `149` menjadi **`266` fitur `float32`**.
  - Pada baris `low_card`, ganti `district_code` dengan `region_district`.
  - Tambahkan baris ke-5: cabang `flags` dengan kolom `amount_tsh_is_zero`, `population_is_zero`, `construction_year_missing`, `gps_height_missing`, `gps_coord_missing`, transformasi `passthrough`, keluaran `5 fitur biner`.
- **Langkah 7 (SMOTENC & *Class Weights*):**
  - Perbarui *class weights*: `0` (*functional*) = `0,6138`; `1` (*functional needs repair*) = `4,5865`; `2` (*non functional*) = `0,8674`.
  - Deskripsi faktual SMOTENC: `make_smotenc_train` menerapkan `SMOTENC(random_state=42, k_neighbors=5)` pada `X_train` setelah pembersihan `WaterPumpCleaner` dan penskalaan numerik (`skew_num` + `num`), tetapi sebelum penyandian kategori (`high_card`, `low_card`, `flags`). Seluruh sub-transformator dan *encoder* hanya di-*fit* pada `X_train` asli tanpa *refit* pada data sintetik. Hasil keluaran berjumlah `67.695` baris (`22.565` per kelas) dengan waktu eksekusi `108,84 detik`, puncak memori `10.320,4 MB`, serta terverifikasi `0` nilai pecahan (`0,00%`) pada seluruh kolom *one-hot* dan `FLAG_COLS`.
- **Tabel 2.7 (Ringkasan Artefak):**
  - Perbarui seluruh dimensi ke `266` fitur (`X_train.csv` `41.554`, `X_val.csv` `8.904`, `X_test.csv` `8.905`), ganti `X_train_smote.csv`/`y_train_smote.csv` menjadi `X_train_smotenc.csv`/`y_train_smotenc.csv` (`67.695` baris, `266` fitur), serta perbarui `class_weights.joblib` menjadi `{0: 0.6138, 1: 4.5865, 2: 0.8674}`.

---

## 4. Revisi Bab 2.3 (Penentuan Model: Rencana Assignment II)

### 4.1 Definisi *Baseline* & Rencana Metode *Tuning* (K6)
- **Lokasi:** Bab 2.3 pembuka & Subbab 2.3.4
- **Teks Baru:**
  - **Definisi *Baseline*:** Model pembanding acuan menggunakan `DummyClassifier(strategy="most_frequent")` yang memprediksi kelas mayoritas (*functional*), menghasilkan akurasi `54,30%` pada himpunan penuh pasca-K2 (`54,31%` pada `X_test`) dan `Macro-F1 = 0,2346` (terhitung analitis dari proporsi kelas tanpa pelatihan model lain).
  - **Metode *Tuning* (K6):** Pencarian *hyperparameter* pada Assignment II menggunakan `Optuna` atau `RandomizedSearchCV` dengan **Stratified 5-Fold Cross-Validation** secara eksklusif pada *training data* (`X_train.csv` / skema SMOTENC di dalam tiap *fold*). *Validation data* (`X_val.csv`) digunakan untuk *early stopping* dan konfirmasi pemilihan model, sedangkan *testing data* (`X_test.csv`) hanya dievaluasi satu kali di tahap akhir.
  - Perbarui jumlah fitur dari `149` menjadi `266`, dan perbarui nama berkas di **Tabel 2.8** dari `X_train_smote.csv` menjadi `X_train_smotenc.csv`.

### 4.2 Koreksi Fakta LightGBM & Penambahan `gamma` pada XGBoost
- **Lokasi:** Tabel 2.8, Subbab 2.3.2 (XGBoost), dan Subbab 2.3.3 (LightGBM)
- **Teks Lama (LightGBM):** Menyatakan arsitektur internal LightGBM menggabungkan GOSS dan EFB secara langsung serta menyebut `"pemfokusan sampel bergradien besar melalui GOSS membantu model menangkap pola kelas minoritas functional needs repair sebesar 7,27%"`.
- **Teks Baru (terverifikasi dokumentasi resmi LightGBM v4.x):**
  - Pada LightGBM, nilai bawaan (*default*) adalah `boosting_type="gbdt"` dengan `data_sample_strategy="bagging"` (`bagging_fraction=1.0`, `bagging_freq=0`). Oleh karena itu, **GOSS tidak aktif secara default**. Sejak LightGBM 4.0.0, GOSS diaktifkan melalui `data_sample_strategy="goss"` dan **tidak dapat digabung** dengan *bagging* (`subsample`/`bagging_fraction` dan `bagging_freq`).
  - **Hapus** klaim bahwa GOSS membantu menangkap pola kelas minoritas.
- **Perbaikan XGBoost:** Tambahkan `gamma` (alias `min_split_loss`, reduksi kerugian minimum untuk pemecahan daun lebih lanjut; *default* `0`) ke daftar *hyperparameter* Subbab 2.3.2 karena penalti kompleksitas jumlah daun sudah disebut di teks.

### 4.3 Tabel Peran *Hyperparameter* dan Rentang Pencarian Awal

#### A. Random Forest (`sklearn.ensemble.RandomForestClassifier`)
| *Hyperparameter* | Peran Resmi (Dokumentasi scikit-learn) | Rentang Pencarian Awal |
| :--- | :--- | :--- |
| `n_estimators` | Jumlah pohon keputusan di dalam *forest* (*default* `100`). | `200–800` |
| `max_depth` | Kedalaman maksimum tiap pohon; membatasi ukuran dan kompleksitas pohon (*default* `None`). | `12–40` atau `None` |
| `min_samples_split` | Jumlah sampel minimum yang dibutuhkan untuk memecah simpul internal (*default* `2`). | `2–20` |
| `min_samples_leaf` | Jumlah sampel minimum pada tiap simpul daun (*default* `1`). | `1–10` |
| `max_features` | Jumlah fitur yang dievaluasi saat mencari pemecahan terbaik (*default* `"sqrt"`). | `"sqrt"`, `"log2"`, `0.2–0.6` |
| `class_weight` | Bobot kelas untuk penalti ketidakseimbangan (`"balanced"`, `"balanced_subsample"`, atau kamus `class_weights.joblib`). | `None`, `"balanced"`, `"balanced_subsample"` |

#### B. XGBoost (`xgboost.XGBClassifier`)
| *Hyperparameter* | Peran Resmi (Dokumentasi XGBoost) | Rentang Pencarian Awal |
| :--- | :--- | :--- |
| `n_estimators` | Jumlah pohon *boosting* (*default* `100`). | `300–1500` (dengan *early stopping*) |
| `learning_rate` | Laju penyusutan kontribusi setiap pohon (*eta*). | `0,01–0,15` |
| `max_depth` | Kedalaman maksimum tiap pohon (*default* `6`). | `4–10` |
| `min_child_weight` | Jumlah minimum bobot instans (*Hessian*) yang dibutuhkan di simpul anak (*default* `1`). | `1–10` |
| `gamma` | Reduksi kerugian minimum (*min_split_loss*) agar pemecahan daun dilakukan (*default* `0`). | `0,0–2,0` |
| `subsample` | Rasio penyampelan baris data latih per pohon (*default* `1`). | `0,6–1,0` |
| `colsample_bytree` | Rasio penyampelan kolom per konstruksi pohon (*default* `1`). | `0,5–1,0` |
| `reg_alpha`, `reg_lambda` | Regularisasi L1 (`reg_alpha`, *default* `0`) dan L2 (`reg_lambda`, *default* `1`) pada bobot daun. | `reg_alpha`: `0–5`; `reg_lambda`: `1–10` |

#### C. LightGBM (`lightgbm.LGBMClassifier`)
| *Hyperparameter* | Peran Resmi (Dokumentasi LightGBM) | Rentang Pencarian Awal |
| :--- | :--- | :--- |
| `n_estimators` | Jumlah pohon *boosting* (*default* `100`). | `300–1500` (dengan *early stopping*) |
| `learning_rate` | Laju pembelajaran *boosting* (*default* `0,1`). | `0,01–0,15` |
| `num_leaves` | Jumlah maksimum daun per pohon pada pertumbuhan *leaf-wise* (*default* `31`). | `31–127` |
| `max_depth` | Kedalaman maksimum tiap pohon; `<= 0` berarti tanpa batas (*default* `-1`). | `-1`, `6–15` |
| `min_child_samples` | Jumlah minimum data di setiap daun (*default* `20`). | `10–60` |
| `subsample` & `subsample_freq` | Rasio dan frekuensi *bagging* baris (`data_sample_strategy="bagging"`; tidak aktif bersama `"goss"`). | `subsample`: `0,6–1,0`; `freq`: `1` atau `5` |
| `colsample_bytree` | Rasio penyampelan fitur per pohon (*default* `1,0`). | `0,5–1,0` |
| `reg_alpha`, `reg_lambda` | Regularisasi L1 dan L2 pada bobot daun (*default* `0,0`). | `0,0–5,0` |

### 4.4 Kelemahan/Asumsi Model & Alasan Pemilihan (`[DITULIS MAHASISWA]`)
- **Lokasi:** Bab 2.3 (setelah Tabel 2.8 dan di akhir Subbab 2.3.1–2.3.3)
- **Daftar Fakta Literatur yang Dapat Dirujuk (`[DITULIS MAHASISWA]`):**
  - *Random Forest:* Berisiko menghasilkan ukuran memori pohon yang besar ketika `max_depth=None` dan `min_samples_leaf=1`; tidak melakukan koreksi galat sekuensial sehingga dapat tertinggal pada batas kelas yang halus dibandingkan *boosting*.
  - *XGBoost:* Sensitif terhadap penyetelan kedalaman pohon (`max_depth`) dan laju belajar (`learning_rate`), serta membutuhkan memori lebih tinggi pada konstruksi histogram/ekspansi orde kedua bila jumlah fitur besar.
  - *LightGBM:* Pertumbuhan *leaf-wise* berisiko *overfitting* pada himpunan data kecil atau bernoise apabila `num_leaves` terlalu besar tanpa pembatasan `min_child_samples` dan `max_depth`; *mode* `goss` tidak kompatibel dengan *bagging*.
  - `[DITULIS MAHASISWA]`: Alasan pemilihan ketiga model berbasis pohon untuk data tabular *Pump It Up* (`266` fitur campuran kontinu, frekuensi, *one-hot*, dan indikator biner).

---

## 5. Revisi Daftar Pustaka (APA Edisi ke-7 Terverifikasi)

Tambahkan referensi primer berikut (seluruh DOI dan metadata terverifikasi melalui pencarian web), susun alfabetis dengan *hanging indent* `1,27 cm`:

1. Bergsma, W. (2013). A bias-correction for Cramér's and Tschuprow's *T*. *Journal of the Korean Statistical Society*, *42*(3), 323–328. https://doi.org/10.1016/j.jkss.2012.10.002
2. Breiman, L. (2001). Random forests. *Machine Learning*, *45*(1), 5–32. https://doi.org/10.1023/A:1010933404324
3. Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). SMOTE: Synthetic minority over-sampling technique. *Journal of Artificial Intelligence Research*, *16*, 321–357. https://doi.org/10.1613/jair.953
4. Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 785–794. https://doi.org/10.1145/2939672.2939785
5. DrivenData. (n.d.). *Pump it Up: Data Mining the Water Table* [Competition]. DrivenData. https://www.drivendata.org/competitions/7/pump-it-up-data-mining-the-water-table/
   *(Tetap pertahankan entri unduhan Kaggle `https://www.kaggle.com/datasets/kingabzpro/drivendata-pump-it-up` dengan penanda tahun/judul berbeda atau sebutkan tautan DrivenData sebagai entri kompetisi dan Kaggle sebagai repositori unduhan).*
6. Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. *Advances in Neural Information Processing Systems*, *30*, 3146–3154.
7. **Rawal, A., Mittal, M., & Jadhav, N. (2026):** Hasil verifikasi web menunjukkan artikel di *The Springer Plaksha Review STEM Research*, *1*(1), 73–83 belum memiliki DOI resmi terindeks; dapat ditambahkan tautan portal jurnal Plaksha (`https://ai3011.plaksha.edu.in/`) bila diperlukan.

---

## 6. Perbaikan Bahasa (EYD V)

### 6.1 Penggantian `"di mana"`, `"ber-kardinalitas"`, dan `"terregularisasi"`
| Lokasi (Draf Laporan) | Teks Lama | Perbaikan EYD V |
| :--- | :--- | :--- |
| Bab 2.1.4 B.4 (Baris 183) | `...pada fitur quantity, di mana kategori dry hampir seluruhnya...` | `...pada fitur quantity, dengan kategori dry yang hampir seluruhnya...` |
| Bab 2.3.2 (Baris 304) | `...secara sekuensial, di mana setiap pohon keputusan baru...` | `...secara sekuensial, yakni setiap pohon keputusan baru...` |
| Bab 2.1.4 B.6 (Baris 195) | `ber-kardinalitas rendah` | `berkardinalitas rendah` |
| Bab 2.2 Tabel 2.5 (Baris 231) | `ber-kardinalitas 37.399` | `berkardinalitas 37.399` |
| Bab 2.2 Langkah 6 (Baris 251) | `ber-kardinalitas tinggi` | `berkardinalitas tinggi` |
| Bab 2.3.2 (Baris 304) | `fungsi objektif terregularisasi` | `fungsi objektif teregularisasi` |

### 6.2 Pemecahan Kalimat Lebih dari 40 Kata (11 Kalimat Terdeteksi)
| Lokasi | Panjang | Usulan Pemecahan |
| :--- | :---: | :--- |
| Bab 1.1 (Baris 61) | 49 kata | Pisahkan kalimat klausa `"Memprediksi status operasional..."` menjadi dua kalimat: (1) definisi tugas klasifikasi multikelas tiga kelas pada data Taarifa dan Kementerian Air Tanzania; (2) tujuan operasionalnya bagi pemeliharaan proaktif dan alokasi anggaran. |
| Bab 2.1.1 (Baris 95) | 50 kata | Pisahkan penyebutan sumber kompetisi DrivenData dan tautan Kaggle dari rincian repositori unduhan pada kalimat kedua. |
| Bab 2.1.2 (Baris 113) | 59 kata | Pisahkan `recorded_by` (konstan) dan lima fitur kategorikal berkardinalitas tinggi menjadi dua kalimat terpisah. |
| Bab 2.2 Langkah 5 (Baris 244) | 50 kata | Pisahkan angka IQR `amount_tsh` dan angka `population` menjadi dua kalimat pendek. |
| Bab 2.2 Langkah 7 (Baris 263) | 43 kata | Pisahkan penjelasan penerapan SMOTENC pada `X_train` dengan kalimat mengenai dipertahankannya distribusi asli *validation data* dan *testing data*. |
| Bab 2.3.1 (Baris 300) | 47 kata | Pecah kalimat sitasi Rawal et al. (2026) sehingga penyebutan fitur hasil pembersihan terpisah dari angka akurasi Optuna (`0,8215`). |
| Bab 2.3.3 (Baris 310) | 55 kata | Pisahkan deskripsi umum optimasi berbasis histogram dari penjelasan ringkas mengenai EFB dan pilihan opsional GOSS. |
| Bab 2.3.3 (Baris 312) | 42 kata | Pisahkan kesesuaian EFB pada matriks `266` fitur dari penjelasan relevansi fitur biner jarang. |
| Bab 2.3.3 (Baris 312) | 52 kata | Pisahkan perbandingan skema *imbalance* (`class_weight`/`sample_weight` vs `X_train_smotenc.csv`) dari daftar *hyperparameter* kunci LightGBM. |
| Bab 2.3.4 (Baris 316) | 49 kata | Pisahkan kalimat evaluasi akhir satu kali pada `X_test.csv` dari rincian daftar metrik evaluasi (Macro-F1, Recall/Precision, Log-Loss, Accuracy). |

---

## 7. Estimasi Batas Halaman (Maksimal 25 Halaman) & Pengingat Deklarasi AI

- **Kondisi Saat Ini:** `25` halaman tepat.
- **Estimasi Dampak Penambahan:**
  - Tabel B.5 (5 region), sub-bagian B.7 + Gambar 2.8, pemisahan Gambar 2.5 menjadi 2.5a dan 2.5b, tabel *hyperparameter* Bab 2.3, serta 6 entri Daftar Pustaka baru diperkirakan menambah sekitar `+3` hingga `+4` halaman.
- **Strategi Pemadatan Wajib agar Tetap `<= 25` Halaman:**
  1. **Pangkas halaman berekor pendek:** Rapatkan spasi sebelum/sesudah tabel dan tinggi gambar (`3,2–3,6 in` alih-alih `4,0+ in`) untuk menghilangkan halaman-halaman yang hanya berisi 2–4 baris di akhir bab (seperti ekor Bab 1 dan Daftar Pustaka).
  2. **Gabungkan penjelasan konsep secara ringkas (1–2 kalimat):** Sisipkan definisi konsep langsung di dalam langkah terkait pada Bab 2.2 alih-alih membuat sub-bagian baru.
  3. **Padatkan Tabel 2.7 dan Tabel *Hyperparameter*:** Gunakan deskripsi satu baris ringkas pada Tabel 2.7 dan kelompokkan kolom tabel *hyperparameter* secara kompak dengan *padding* sel `3–4 pt`.
  4. **Susun Daftar Pustaka 10–11 pt (atau spasi baris `1,15`)** apabila halaman akhir melebihi 25 halaman, atau atur ukuran Gambar 2.5a/2.5b berdampingan (*side-by-side*) dalam satu baris tabel tanpa bingkai.
- **Pengingat Wajib:** Jangan lupa melampirkan **Formulir Deklarasi Penggunaan AI (`BINUS UNIVERSITY ARTIFICIAL INTELLIGENCE USE DECLARATION FORM`)** sesuai ketentuan pengumpulan tugas mata kuliah.

# Tabel Pembaruan Angka Terbaru (Pasca-K2, K3, K4, K5, dan SMOTENC)

Dokumen ini merangkum seluruh perubahan angka dari versi laporan sebelumnya (59.400 baris, 149 fitur, SMOTE biasa) ke hasil eksekusi terbaru `notebooks/01_eda_and_preprocessing.ipynb` (59.363 baris pasca-K2, 266 fitur, SMOTENC). Seluruh angka diverifikasi langsung dari keluaran notebook dan berkas di `data/processed/`.

---

## 1. Ringkasan Perubahan Angka Utama

| No. | Metrik / Lokasi Laporan | Nilai Lama | Nilai Baru | Catatan |
| :---: | :--- | :--- | :--- | :--- |
| 1 | Jumlah baris berlabel pasca-K2 (Bab 2.1.1, 2.1.2, 2.2) | 59.400 baris | 59.363 baris | Dihapus 37 baris duplikat fitur (34 grup berlabel identik = 36 baris berlebih; 1 grup konflik label `id=58343` vs `id=498` = 1 baris berlebih dipertahankan baris pertama) |
| 2 | Distribusi kelas `status_group` (Tabel 2.3) | *functional*: 32.259 (54,31%, rasio 7,47:1); *non functional*: 22.824 (38,42%, rasio 5,29:1); *functional needs repair*: 4.317 (7,27%, rasio 1,00:1) | *functional*: 32.236 (54,30%, rasio 7,47:1); *non functional*: 22.813 (38,43%, rasio 5,29:1); *functional needs repair*: 4.314 (7,27%, rasio 1,00:1) | Total 59.363 baris pasca-K2 |
| 3 | Hasil *stratified split* 70/15/15 (Tabel 2.4) | *Training*: 41.580 (22.581 / 3.022 / 15.977); *Validation*: 8.910 (4.839 / 647 / 3.424); *Testing*: 8.910 (4.839 / 648 / 3.423) | *Training*: 41.554 (22.565 / 3.020 / 15.969); *Validation*: 8.904 (4.835 / 647 / 3.422); *Testing*: 8.905 (4.836 / 647 / 3.422) | Urutan kolom: *functional* / *functional needs repair* / *non functional* |
| 4 | Jumlah fitur keluaran `ColumnTransformer` (Bab 2.2, 2.3, Tabel 2.6, 2.7) | 149 fitur | 266 fitur | Kenaikan berasal dari `region_district` (132 nilai unik menggantikan `district_code` 20 nilai unik) dan 5 fitur biner `FLAG_COLS` (K3, K4, K5) |
| 5 | *Class weights* seimbang (Bab 2.2 Langkah 7, Tabel 2.7) | `{0: 0.6138, 1: 4.5864, 2: 0.8675}` | `{0: 0.6138, 1: 4.5865, 2: 0.8674}` | Dihitung ulang pada `y_train` pasca-K2 (`41.554` baris) |
| 6 | Jumlah baris *oversampling* & waktu eksekusi (Bab 2.2 Langkah 7, Tabel 2.7) | 67.743 baris (22.581 per kelas, SMOTE biasa) | 67.695 baris (22.565 per kelas, SMOTENC) | Berkas baru `X_train_smotenc.csv` dan `y_train_smotenc.csv`; waktu eksekusi `108,84 detik`, puncak memori `10.320,4 MB`, 0% pecahan OHE/FLAG |
| 7 | Titik koordinat geografis valid (Bab 2.1.4 B.5, Gambar 2.4) | 57.588 titik | 57.587 titik (97,01% dari 59.363 baris) | Berkurang 1 titik akibat penghapusan baris duplikat berkoordinat valid |
| 8 | Diagnostik IQR Langkah 5 pada `X_train` (Bab 2.2 Langkah 5) | `amount_tsh`: batas atas 62,5 (7.868 baris / 18,92%); `population`: batas atas 537,5 (7,30%) | `amount_tsh`: Q1=0,0, Q3=20,0, IQR=20,0, batas atas 50,0 (7.804 baris / 18,78%); `population`: Q1=0,0, Q3=214,0, IQR=214,0, batas atas 535,0 (3.056 baris / 7,35%) | Pada `gps_height` mentah: Q1=0,0, Q3=1320,0, batas atas 3300,0 (0 baris / 0,00%) |
| 9 | Jumlah kolom dipangkas (Tabel 2.5) | 15 kolom `DROP_COLS` + `date_recorded` (total 16 kolom) | 15 kolom `DROP_COLS` + `date_recorded` + `district_code` (total 17 kolom mentah dilepas; `region_district` ditambahkan ke `low_card`) | `district_code` tetap dipakai internal untuk imputasi hierarkis `(region, district_code)` sebelum dilepas |

---

## 2. Pembaruan Tabel 2.2 (*Explicit* vs. *Disguised Missing Values*)

| Kolom / Kondisi | Tipe Nilai Hilang | Nilai Lama (59.400 baris) | Nilai Baru Pasca-K2 (59.363 baris) | Persentase Baru (%) |
| :--- | :--- | ---: | ---: | ---: |
| `scheme_name` | *Explicit* `NaN` | 28.810 | 28.782 | 48,48% |
| `scheme_management` | *Explicit* `NaN` | 3.878 | 3.878 | 6,53% |
| `installer` | *Explicit* `NaN` | 3.655 | 3.655 | 6,16% |
| `funder` | *Explicit* `NaN` | 3.637 | 3.637 | 6,13% |
| `public_meeting` | *Explicit* `NaN` | 3.334 | 3.314 | 5,58% |
| `permit` | *Explicit* `NaN` | 3.056 | 3.056 | 5,15% |
| `subvillage` | *Explicit* `NaN` | 371 | 371 | 0,62% |
| `wpt_name` | *Explicit* `NaN` | 2 | 2 | 0,00% |
| `longitude == 0` | *Disguised zero* (*Null Island*) | 1.812 | 1.776 | 2,99% |
| `latitude > -0.01` | *Disguised sentinel* (`-2e-08`, *Null Island*) | 1.812 | 1.776 | 2,99% |
| `gps_height == 0` | *Disguised zero altitude* | 20.438 | 20.401 | 34,37% |
| `gps_height < 0` | Elevasi pesisir valid hingga `-90` (dipertahankan) | 1.496 | 1.496 | 2,52% |
| `construction_year == 0` | *Disguised missing year* | 20.709 | 20.672 | 34,82% |
| `amount_tsh == 0` | Nilai nol dipertahankan + fitur biner `amount_tsh_is_zero` (K3) | 41.639 | 41.602 | 70,08% |
| `population == 0` | Nilai nol dipertahankan + fitur biner `population_is_zero` (K3) | 21.381 | 21.344 | 35,96% |
| `funder` dalam `{'0', 'none'}` | *Disguised placeholder string* | 777 | 777 | 1,31% |
| `installer` dalam `{'0', 'none'}` | *Disguised placeholder string* | 777 | 777 | 1,31% |

---

## 3. Data Numerik Tambahan Pendukung Revisi Laporan (Fase 4)

### 3.1 Lima Region dengan Tingkat Kegagalan Tertinggi (B.5)

| Peringkat | Region | Jumlah Pompa | *Non Functional* (%) | *Functional Needs Repair* (%) | *Functional* (%) |
| :---: | :--- | ---: | ---: | ---: | ---: |
| 1 | Lindi | 1.546 | 64,23% | 6,02% | 29,75% |
| 2 | Mtwara | 1.730 | 62,43% | 7,28% | 30,29% |
| 3 | Tabora | 1.959 | 54,42% | 2,30% | 43,29% |
| 4 | Rukwa | 1.808 | 53,43% | 7,47% | 39,10% |
| 5 | Mara | 1.969 | 51,96% | 3,05% | 45,00% |

### 3.2 Lima Pasangan Korelasi Spearman Tertinggi (B.6)

| Peringkat | Variabel 1 | Variabel 2 | Spearman `rho` | `|rho|` |
| :---: | :--- | :--- | ---: | ---: |
| 1 | `gps_height` | `longitude` | -0,6343 | 0,6343 |
| 2 | `longitude` | `population` | 0,3548 | 0,3548 |
| 3 | `amount_tsh` | `population` | 0,3423 | 0,3423 |
| 4 | `longitude` | `latitude` | -0,2997 | 0,2997 |
| 5 | `gps_height` | `latitude` | 0,2573 | 0,2573 |

### 3.3 Distribusi Temporal per Tahun Pencatatan (B.7)

| Tahun (`year_recorded`) | Jumlah Pompa | *Functional* (%) | *Needs Repair* (%) | *Non Functional* (%) |
| :---: | ---: | ---: | ---: | ---: |
| 2002 | 1 | 100,00% | 0,00% | 0,00% |
| 2004 | 30 | 33,33% | 3,33% | 63,33% |
| 2011 | 28.661 | 56,56% | 6,32% | 37,12% |
| 2012 | 6.411 | 48,67% | 5,63% | 45,70% |
| 2013 | 24.260 | 53,15% | 8,82% | 38,03% |

### 3.4 Perbandingan IQR Global vs. Dalam Grup `(region, district_code)` pada `X_train` (C.1)

| Kolom | IQR Global | Grup Valid (`n >= 2`) | Median IQR Dalam Grup | Rata-rata IQR Dalam Grup | Penurunan Median IQR (%) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `gps_height` | 1.104,0 | 88 | 144,88 | 210,80 | 86,88% |
| `construction_year` | 21,0 | 86 | 14,00 | 15,68 | 33,33% |

### 3.5 *Baseline* Tebak Mayoritas (`DummyClassifier(strategy="most_frequent")`)

- **Pada himpunan penuh pasca-K2 (`59.363` baris):** Akurasi = `54,30%` (`0,5430`), Macro-F1 = `0,2346`.
- **Pada *testing data* (`X_test`, `8.905` baris):** Akurasi = `54,31%` (`0,5431`), Macro-F1 = `0,2346`.

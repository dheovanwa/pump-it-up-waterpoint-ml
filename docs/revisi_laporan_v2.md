# Lembar Revisi Laporan Putaran 2 (`COMP8079041`)

Dokumen ini memuat panduan revisi putaran kedua untuk menyempurnakan laporan **Assignment I** di Google Docs berdasarkan hasil verifikasi notebook terbaru, dokumentasi resmi pustaka (`XGBoost`, `LightGBM`), serta audit literatur. Seluruh isi disusun dalam Bahasa Indonesia baku (EYD V) dengan istilah asing dicetak *miring* dan nama kolom/kode menggunakan format kode.

---

## A. Penghapusan Seluruh Label Kode Keputusan Internal (Prioritas Tertinggi)

Seluruh kode keputusan internal yang masih tertinggal pada teks laporan maupun diagram alur wajib dihapus dan diganti dengan deskripsi teknis biasa:

| No. | Lokasi di Laporan | Kutipan Teks Lama | Teks Baru (Bersih Tanpa Kode Internal) | Alasan Singkat |
| :---: | :--- | :--- | :--- | :--- |
| 1 | Bab 2.2 Langkah 1 | `Setelah penghapusan 37 duplikat fitur [label kode keputusan kedua], 59.363 baris data dibagi...` | `Setelah penghapusan 37 baris duplikat fitur, 59.363 baris data dibagi...` | Menghilangkan kode internal agar narasi murni teknis. |
| 2 | Bab 2.2 Langkah 2 | `...membentuk fitur komposit region_district pada [label kode keputusan kelima]...` | `...membentuk fitur komposit region_district...` | Menghilangkan kode internal pada deskripsi *pruning*. |
| 3 | Bab 2.2 Langkah 3 | `...dan gps_coord_missing [label kode keputusan keempat].` | `...dan gps_coord_missing sebelum penggantian nilai nol terselubung.` | Menjelaskan urutan teknis tanpa kode keputusan. |
| 4 | Bab 2.2 Langkah 4 | `...dibentuk pada [label kode keputusan kelima] untuk menggantikan district_code...` | `...dibentuk untuk menggantikan district_code...` | Menghilangkan kode internal pada langkah *feature engineering*. |
| 5 | Bab 2.2 Langkah 5 (Judul) | `5. Penanganan Outlier (safe_log1p, RobustScaler, dan Indikator Nol [label kode keputusan ketiga])` | `5. Penanganan Outlier (safe_log1p, RobustScaler, dan Indikator Nol)` | Menjaga konsistensi judul langkah tanpa kode internal. |
| 6 | Bab 2.2 Langkah 5 (Isi) | `...indikator biner amount_tsh_is_zero dan population_is_zero [label kode keputusan ketiga]...` | `...indikator biner amount_tsh_is_zero dan population_is_zero...` | Menghilangkan kode internal di paragraf Langkah 5. |
| 7 | Bab 2.2 Langkah 7 | `...pada y_train pasca-[label kode keputusan kedua] dengan bobot...` | `...pada y_train pasca-deduplikasi dengan bobot...` | Mengganti label internal dengan istilah deskriptif. |
| 8 | Bab 2.3.4 | `Sesuai ketetapan [label kode keputusan keenam], pencarian hyperparameter...` | `Pencarian hyperparameter pada Assignment II akan menggunakan...` | Menghapus rujukan kode internal di protokol evaluasi. |
| 9 | Bab 2.2 Gambar 2.7 | Node `"Hapus Duplikat Fitur [label kode kedua]"` dan `"(Flag [label kode ketiga/keempat] + region_district [label kode kelima])"` | Node `"Hapus Duplikat Fitur (59.363 baris bersih)"` dan `"(Indikator Biner + region_district)"` | Menggunakan berkas terbaru `reports/figures/gambar_2_7.png` (`200 dpi`). |

---

## B. Bab 1.1: *Baseline* pada `X_val` dan Target Berbasis Macro-F1 serta *Recall*

- **Lokasi:** Bab 1.1 (Paragraf 2, kalimat kedua dan ketiga)
- **Teks Lama:**
  > `"Pada himpunan data berjumlah 59.363 baris bersih, kelas mayoritas functional mencapai 54,30%, sehingga model acuan tebak mayoritas (DummyClassifier) hanya menghasilkan akurasi 54,31% pada testing data dan Macro-F1 = 0,2346. Oleh sebab itu, target pemodelan pada fase selanjutnya diarahkan untuk melampaui tolok ukur baseline tersebut serta mendekati capaian literatur di atas 80% dengan tetap menjaga recall kelas minoritas (Pathak & Shalini, 2023; Rawal et al., 2026)."`
- **Teks Baru:**
  > `"Pada himpunan data penuh berjumlah 59.363 baris bersih, proporsi kelas mayoritas functional sebesar 54,30%, dan evaluasi model acuan tebak mayoritas (DummyClassifier) pada validation data X_val (8.904 baris) menghasilkan akurasi 54,30% serta Macro-F1 sebesar 0,2346. Oleh sebab itu, target pemodelan pada fase selanjutnya diarahkan untuk meningkatkan skor Macro-F1 secara substansial melampaui baseline 0,2346 serta menjaga recall kelas minoritas functional needs repair (7,27%), sekaligus tetap kompetitif terhadap tolok ukur literatur yang melaporkan akurasi 82,15% pada Random Forest (Rawal et al., 2026) serta performa komparatif XGBoost dan LightGBM pada himpunan data Pump It Up (Pathak & Shalini, 2023)."`
- **Alasan Singkat:** Menghindari evaluasi *baseline* pada `X_test` (menjaga *testing data* tetap murni untuk evaluasi akhir), menyeragamkan angka `54,30%` pada data penuh dan `X_val`, serta memfokuskan target pada metrik yang sensitif terhadap ketimpangan kelas (Macro-F1 dan *recall* minoritas) sambil menempatkan angka literatur sesuai metrik yang benar-benar dilaporkan.

---

## C. Bab 2.1.1: Alasan Faktual Penanganan Grup Duplikat Berlabel Konflik

- **Lokasi:** Bab 2.1.1 (Paragraf pasca-Tabel 2.1, kalimat terakhir)
- **Teks Lama:**
  > `"Seluruh 37 baris duplikat fitur tersebut dihapus sebelum pemisahan data dengan mempertahankan kemunculan pertama sehingga menghasilkan 59.363 baris bersih."`
- **Teks Baru:**
  > `"Seluruh 37 baris duplikat berlebih dihapus sebelum pemisahan data dengan mempertahankan kemunculan pertama sehingga menghasilkan 59.363 baris bersih. Khusus untuk satu pasangan duplikat dengan label berbeda (id=58343 dan id=498), kemunculan pertama tetap dipertahankan karena hanya mewakili 1 baris dari 59.400 baris (0,0017%), sehingga keputusan deterministik ini tidak mengubah proporsi kelas secara material."`
- **Alasan Singkat:** Memberikan dasar faktual yang transparan mengenai alasan baris pertama dipertahankan pada satu-satunya grup duplikat yang memiliki konflik label.

---

## D. Bab 2.1.3, Tabel 2.2: Penyesuaian Judul Kolom

- **Lokasi:** Bab 2.1.3, Tabel 2.2 (baris *header*, kolom ke-2)
- **Teks Lama:** `"Tipe Nilai Hilang"`
- **Teks Baru:** `"Tipe/Perlakuan"`
- **Alasan Singkat:** Baris `amount_tsh == 0` dan `population == 0` tidak diperlakukan sebagai nilai hilang, melainkan dipertahankan nilainya bersama fitur penanda biner, sehingga label kolom `"Tipe/Perlakuan"` lebih akurat.

---

## E. Bab 2.1.4: Pembaruan B.5, B.6, dan B.7

### E.1 Sub-bagian B.5 (Verifikasi Klaim Joseph et al., 2019)
- **Lokasi:** Bab 2.1.4 Poin B.5 (paragraf analisis setelah Tabel 2.4)
- **Hasil Verifikasi Web:** Studi Bank Dunia oleh Joseph et al. (2019) (*Policy Research Working Paper No. 8729*) memang secara langsung menganalisis faktor **hidrogeologi dan akuifer** (kedalaman air tanah, akuifer berdebit rendah yang memicu kegagalan tahun pertama) serta **kapasitas kelembagaan dan pengelolaan** (kelemahan komite desa dibandingkan operator swasta atau otoritas air formal).
- **Teks Baru:**
  > `"Tabel 2.4 dan Gambar 2.4 menunjukkan kesenjangan keandalan regional yang tajam, dengan Lindi (64,23% non functional) dan Mtwara (62,43%) melampaui tiga kali lipat tingkat kegagalan Iringa (19,46% non functional, 78,22% functional). Temuan studi empiris Bank Dunia di Tanzania mengonfirmasi bahwa disparitas spasial semacam ini dipengaruhi oleh interaksi antara kendala hidrogeologi akuifer setempat (terutama pada kegagalan dini tahun pertama) dan perbedaan kapasitas teknis serta finansial pengelola titik air (Joseph et al., 2019)."`

### E.2 Sub-bagian B.6 (Lima Nilai *Bias-Corrected Cramér's V* Tertinggi)
- **Lokasi:** Bab 2.1.4 Poin B.6 (paragraf akhir setelah Gambar 2.5b)
- **Teks Lama:** Menyebutkan empat nama fitur terkuat tanpa mencantumkan angka koefisiennya.
- **Teks Baru:**
  > `"Sementara itu, Gambar 2.5b menegaskan lima fitur kategorikal dengan nilai bias-corrected Cramér's V tertinggi terhadap status_group, yakni quantity (0,31), waterpoint_type (0,25), extraction_type (0,25), region (0,20), dan payment_type (0,18)."`
- **Alasan Singkat:** Menyajikan bukti kuantitatif terukur hasil perhitungan pada `59.363` baris data.

### E.3 Sub-bagian B.7 (Gambar 2.6 Terbaru & Efek Gelombang Survei)
- **Lokasi:** Bab 2.1.4 Poin B.7 (Gambar 2.6 dan paragraf analisisnya)
- **Teks Lama:** Menggunakan gambar lama yang masih menampilkan batang `2002` (`n=1`) dan `2004` (`n=30`) pada panel proporsi tanpa label `n=`, dan belum mengulas komposisi wilayah per tahun.
- **Teks Baru:**
  1. Ganti Gambar 2.6 dengan `reports/figures/gambar_2_6.png` (`200 dpi`). Pada keterangan gambar, jelaskan bahwa panel proporsi `status_group` mengecualikan tahun dengan `n < 100` (`2002` dan `2004`) serta menampilkan label jumlah sampel `n=` di atas setiap batang (`2011`: `n=28.661`, `2012`: `n=6.411`, `2013`: `n=24.260`).
  2. Tambahkan tabel ringkas komposisi 5 region teratas per tahun gelombang survei (`year_recorded` x `region`):

| Tahun (`n` Total) | Lima Region Terbanyak & Kontribusinya | Total Kontribusi Top-5 |
| :---: | :--- | :---: |
| `2011` (`28.661`) | `Iringa` (`18,47%`), `Mbeya` (`16,18%`), `Morogoro` (`13,97%`), `Kagera` (`11,55%`), `Mwanza` (`9,65%`) | `69,82%` |
| `2012` (`6.411`) | `Shinyanga` (`50,73%`), `Tabora` (`25,75%`), `Mara` (`19,08%`), `Mwanza` (`4,43%`), `Morogoro` (`0,02%`) | `100,00%` |
| `2013` (`24.260`) | `Kilimanjaro` (`18,05%`), `Arusha` (`13,81%`), `Kigoma` (`11,61%`), `Ruvuma` (`10,88%`), `Singida` (`8,63%`) | `62,98%` |

  3. **Analisis Penalaran:**
     > `"Tabulasi silang antara year_recorded dan region memperlihatkan bahwa fluktuasi tingkat kegagalan antar-tahun tidak semata-mata mencerminkan perubahan kondisi pompa seiring waktu, melainkan sangat dipengaruhi oleh komposisi wilayah tiap gelombang survei. Secara khusus, penurunan proporsi functional pada tahun 2012 (48,67%) dibandingkan tahun 2011 (56,56%) berkaitan erat dengan fakta bahwa 95,56% pencatatan tahun 2012 berasal dari tiga wilayah spesifik (Shinyanga 50,73%, Tabora 25,75%, dan Mara 19,08%), sedangkan survei tahun 2011 didominasi wilayah dengan tingkat keberfungsian lebih tinggi seperti Iringa (18,47%). Dengan demikian, fitur year_recorded perlu diperlakukan sebagai penanda gelombang survei sekaligus konteks temporal ketika berinteraksi dengan fitur geografis (Rawal et al., 2026)."`

---

## F. Bab 2.2: Pra-pemrosesan Data (Langkah 3, 5, 6, dan 7)

### F.1 Langkah 3: Proporsi *Fallback* Imputasi & Peran Kolom Penanda
- **Lokasi:** Bab 2.2 Langkah 3 (kalimat terakhir)
- **Teks Lama:**
  > `"Diagnostik pada X_train menunjukkan median IQR dalam grup (region, district_code) untuk gps_height turun sebesar 86,88% dari IQR global 1.104,0 menjadi 144,88 pada 88 grup valid. Penurunan serupa terjadi pada construction_year, yakni turun 33,33% dari IQR global 21,0 menjadi 14,00 pada 86 grup valid. Penurunan variabilitas lokal tersebut membenarkan penggunaan imputasi median hierarkis karena kondisi geografis dan periode pembangunan pompa bersifat terklaster secara administratif (Joseph et al., 2019)."`
- **Teks Baru:**
  > `"Diagnostik pada X_train menunjukkan median IQR dalam grup (region, district_code) untuk gps_height turun 86,88% (dari IQR global 1.104,0 menjadi 144,88 pada 88 grup valid) dan untuk construction_year turun 33,33% (dari 21,0 menjadi 14,00 pada 86 grup valid). Meskipun demikian, audit cakupan imputasi pada X_train mengungkap bahwa empat region (Dodoma, Kagera, Mbeya, dan Tabora) kehilangan 100% nilai kedua kolom tersebut, sehingga pengisian dari level (region, district_code) hanya mencakup 7,51% nilai hilang gps_height dan 10,15% pada construction_year, level region mencakup 33,03% dan 31,16%, sedangkan sisanya (59,46% dan 58,69%) jatuh ke median global. Oleh karena itu, imputasi hierarkis meningkatkan ketepatan lokal pada sekitar 40,5%–41,3% kasus yang memiliki statistik wilayah, sementara keberadaan kolom penanda biner gps_height_missing dan construction_year_missing berperan krusial agar model berbasis pohon dapat membedakan nilai hasil imputasi global dari pengukuran asli. Sebagai penyempurnaan pada Assignment II, metode imputasi kNN spasial berbasis koordinat longitude dan latitude dicatat untuk mengurangi ketergantungan pada median global di wilayah dengan data hilang penuh."`
- **Alasan Singkat:** Menyampaikan keterbatasan cakupan imputasi hierarkis secara jujur dan menghubungkannya langsung dengan peran indikator hilang serta rencana kNN spasial di Assignment II.

### F.2 Langkah 5: Penyeragaman Persentase Nol `amount_tsh` dan `population`
- **Lokasi:** Bab 2.2 Langkah 5 (kalimat terakhir)
- **Teks Lama:** `"...nilai nol pada amount_tsh (70,1%) dan population (35,8%) dipertahankan..."`
- **Teks Baru:** `"...nilai nol pada amount_tsh (70,1% pada X_train; 70,08% pada data penuh di Tabel 2.2) dan population (35,8% pada X_train; 35,96% pada data penuh di Tabel 2.2) dipertahankan..."`
- **Alasan Singkat:** Menjelaskan perbedaan kecil persentase secara eksplisit sebagai akibat perbedaan cakupan himpunan (`X_train` vs data penuh).

### F.3 Langkah 6 & Tabel 2.6: Penyelarasan Alasan Pembuangan `region_code` dan Retensi Tiga Tingkat Lokasi
- **Lokasi:** Bab 2.2 Langkah 6 (setelah atau di dalam penjelasan Tabel 2.6)
- **Fakta Terukur:** `region` (`21` nilai unik, *one-hot*), `region_district` (`132` nilai unik yang bersarang di dalam `region`, *one-hot*), `lga` (`125` nilai unik, *frequency-encoded*).
- **Teks Baru:**
  > `"Pada aspek geografis, kolom numerik region_code dilepas karena sekadar pengidentifikasi administratif yang redundan secara langsung terhadap region tanpa makna ordinal. Sebaliknya, representasi lokasi pada tiga resolusi berbeda, yakni region (21 kategori, one-hot), region_district (132 kombinasi distrik di dalam region, one-hot), dan lga (125 pemerintah lokal, frequency-encoded), tetap dipertahankan. Meskipun fitur-fitur tersebut saling bersarang secara hierarkis, model ensemble berbasis pohon tidak sensitif terhadap kolinearitas antarfitur dan justru memperoleh fleksibilitas pemecahan simpul dari tingkat makro provinsi hingga tingkat mikro distrik dan otoritas lokal."`
- **Alasan Singkat:** Menyelaraskan alasan penghapusan `region_code` dengan dipertahankannya `region`, `region_district`, dan `lga` secara konsisten.

### F.4 Langkah 7: Keterbatasan Konsistensi Indikator Nol pada Baris Sintetik `SMOTENC`
- **Lokasi:** Bab 2.2 Langkah 7 (kalimat terakhir)
- **Teks Baru (Tambahan 1 Kalimat):**
  > `"Sebagai keterbatasan teknis metode resample campuran, pemeriksaan pada 26.141 baris sintetik hasil SMOTENC menemukan ketidaksesuaian antara indikator nol dan nilai numerik terinterpolasi pada 0,50% baris (132 baris) untuk pasangan amount_tsh dan amount_tsh_is_zero serta 0,31% baris (82 baris) untuk population dan population_is_zero, karena fitur kontinu diinterpolasi secara linear sementara indikator diskret mengambil modus tetangga terdekat."`
- **Alasan Singkat:** Mencatat efek samping interpolasi `SMOTENC` secara objektif berdasarkan hasil audit notebook.

---

## G. Bab 2.3: Koreksi Teknis XGBoost & Pembaruan Protokol Evaluasi Assignment II

### G.1 Subbab 2.3.2: Koreksi Fakta `tree_method` Default XGBoost
- **Lokasi:** Bab 2.3.2 (kalimat terakhir)
- **Teks Lama:**
  > `"Namun, XGBoost sensitif terhadap kombinasi learning_rate dan max_depth serta menuntut biaya komputasi lebih tinggi pada matriks berdimensi lebar dibandingkan binning histogram LightGBM."`
- **Teks Baru (terverifikasi dokumentasi resmi XGBoost >= 2.0 via Context7):**
  > `"Namun, XGBoost sensitif terhadap interaksi learning_rate, max_depth, dan n_estimators, menerapkan pertumbuhan pohon level-wise, serta tidak memiliki mekanisme Exclusive Feature Bundling (EFB) untuk memadatkan blok one-hot yang jarang, meskipun sejak versi 2.0 parameter bawaan tree_method='auto' sudah menggunakan algoritma histogram ('hist')."`
- **Alasan Singkat:** Mengoreksi klaim lama yang menganggap XGBoost belum memakai *binning* histogram secara *default*.

### G.2 Subbab 2.3.4: Protokol Validasi Silang, *Early Stopping*, dan *Baseline* `X_val`
- **Lokasi:** Bab 2.3.4 (keseluruhan paragraf)
- **Teks Lama:** Menyebutkan `SMOTENC` di dalam CV secara umum dan *baseline* pada `X_test` (`54,31%`).
- **Teks Baru:**
  > `"Pencarian hyperparameter pada Assignment II akan menerapkan Stratified 5-Fold Cross-Validation secara eksklusif pada X_train.csv (41.554 baris), dengan objek preprocessor di-fit ulang di dalam setiap fold guna mencegah kebocoran data lintas-fold. Mengingat biaya komputasi SMOTENC yang memerlukan sekitar 104–109 detik dan puncak memori sekitar 10 GB per eksekusi, pembangkitan data sintetik SMOTENC dilakukan satu kali untuk setiap fold (lima kali total) lalu disimpan agar dapat dipakai ulang di seluruh percobaan Optuna. Proses tuning utama dijalankan menggunakan skema class weights, kemudian skema SMOTENC dibandingkan secara adil pada konfigurasi terbaik masing-masing model; pemantauan early stopping dilakukan terhadap fold validasi di dalam CV, sedangkan X_val.csv (8.904 baris) dikhususkan untuk konfirmasi akhir kandidat terbaik sebelum evaluasi tunggal pada X_test.csv (8.905 baris). Seluruh model dievaluasi dengan metrik utama Macro-F1 serta Recall/Precision per kelas, Multi-class Log-Loss, dan Classification Accuracy, dibandingkan terhadap baseline tebak mayoritas DummyClassifier pada X_val (Accuracy = 54,30%, Macro-F1 = 0,2346)."`
- **Alasan Singkat:** Memisahkan peran *inner CV fold* (*early stopping*), `X_val` (konfirmasi akhir & *baseline*), dan `X_test` (evaluasi tunggal akhir) serta mengoptimalkan biaya komputasi `SMOTENC`.

---

## H. Daftar Pustaka: Verifikasi Rawal et al. (2026)

- **Lokasi:** Daftar Pustaka (entri Rawal, Mittal, & Jadhav, 2026)
- **Status Verifikasi:** Entri pada dokumen Google Docs saat ini sudah memuat URL resmi artikel `https://plaksha.edu.in/ctlc/springer-nature/stem-research/maintenance-of-waterpoints` dan rentang halaman `73–91`. Melalui pencarian web pada domain `plaksha.edu.in`, halaman awal `73` pada *The Springer Plaksha Review STEM Research* Volume 1 Issue 1 terverifikasi secara langsung, dan angka `91` konsisten dengan bagian akhir artikel pada URL resmi tersebut. Tidak ada perubahan tambahan yang diperlukan pada Daftar Pustaka apabila telah menerapkan revisi putaran sebelumnya.

---

## I. Kelengkapan Pengumpulan & Estimasi Batas Halaman

- **Batas Halaman (Maksimal 25 Halaman):** Dokumen Google Docs saat ini berjumlah **23 halaman**. Penambahan tabel komposisi wilayah per tahun (`B.7`), rincian *fallback* imputasi (`Langkah 3`), penyelarasan retensi tiga tingkat lokasi (`Langkah 6`), serta penyesuaian protokol `2.3.4` diperkirakan menambah sekitar `+0,5` hingga `+1` halaman sehingga total tetap **23–24 halaman** (aman di bawah batas 25 halaman).
- **Pengingat Wajib:** Pastikan melampirkan **Formulir Deklarasi Penggunaan AI (`BINUS UNIVERSITY ARTIFICIAL INTELLIGENCE USE DECLARATION FORM`)** sesuai ketentuan pengumpulan tugas mata kuliah COMP8079041.

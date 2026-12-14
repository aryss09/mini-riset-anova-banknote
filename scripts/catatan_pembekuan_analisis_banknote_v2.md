# Catatan Audit dan Pembekuan Analisis

## Status

**Status: HASIL INFERENSIAL v4.3 DIBEKUKAN SEBAGAI REKAMAN KOMPUTASI; AUDIT OVERLAP AKTUAL MASIH MENUNGGU EKSEKUSI V2.**

Pemeriksaan kode `scripts/02_experiment.py` menemukan bahwa audit versi pertama merekonstruksi split dengan cara yang tidak sesuai. Eksperimen asli tidak memakai kandidat pertama dari `GroupShuffleSplit`. Fungsi `generate_group_split()` membangkitkan 1.000 kandidat, menolak kandidat yang tidak memuat seluruh kelas, menolak signature data uji yang sudah dipakai dalam rasio yang sama, lalu memilih kandidat dengan skor minimum. Skrip audit v2 sudah dibuat untuk mereplikasi langkah tersebut.

Ukuran split aktual belum dapat dinyatakan cocok sampai skrip v2 dijalankan pada dataset dan `experiment_results.csv` asli. Karena itu, belum ada angka overlap aktual yang boleh dilaporkan.

## 1. Desain eksperimen yang dikunci

- Desain faktorial: 3 metode normalisasi × 3 rasio data latih:data uji.
- Normalisasi: StandardScaler, MinMaxScaler, dan RobustScaler.
- Rasio: 60:40, 70:30, dan 80:20.
- Replikasi: 12 partisi pada setiap rasio.
- Total: 9 kombinasi perlakuan, 36 partisi, dan 108 baris eksperimen.
- Satu partisi dipakai bersama oleh ketiga metode normalisasi. Ketiga hasil dalam satu partisi diperlakukan sebagai pengamatan berpasangan.
- Model: SVM kernel RBF, C=1.0, gamma="scale", class_weight=None.
- Dataset: UCI Banknote Authentication, 1.372 baris, empat fitur numerik dan satu label biner. Dataset berisi fitur hasil ekstraksi wavelet, bukan citra uang kertas.
- Split: GroupShuffleSplit dengan grup duplikasi yang dibentuk dari gabungan empat fitur dan label `class`. Baris dengan empat fitur serta label identik ditempatkan dalam grup yang sama agar tidak tersebar antara data latih dan data uji.

Ukuran split yang tercatat:

| Rasio | Data latih | Data uji |
|---|---:|---:|
| 60:40 | 823 | 549 |
| 70:30 | 960 | 412 |
| 80:20 | 1.098 | 274 |

## 2. Audit independensi partisi

### 2.1 Algoritma pembentukan partisi yang sebenarnya

Audit harus mereplikasi `scripts/02_experiment.py`, bukan menjalankan satu split langsung dari setiap seed. Kode eksperimen menunjukkan proses berikut:

1. `X` berisi empat fitur `variance`, `skewness`, `curtosis`, dan `entropy`, dengan tipe float.
2. ID grup dibuat dari gabungan empat fitur dan label `class` melalui `pd.factorize(pd.MultiIndex.from_frame(data), sort=False)`.
3. Setiap pengulangan menjalankan `GroupShuffleSplit` dengan `N_SPLIT_CANDIDATES = 1000`.
4. Kandidat tanpa seluruh kelas pada data latih atau data uji ditolak.
5. Kandidat dengan signature grup data uji yang sudah terpilih dalam rasio yang sama ditolak.
6. Kandidat valid dinilai dengan rumus:

   `score = size_error + 2 * train_class_error + 2 * test_class_error`

7. Algoritma memilih kandidat dengan skor terendah. Jika skor sama, kandidat pertama yang mencapai skor minimum dipertahankan karena kode menggunakan perbandingan strict `<`.
8. `used_partitions` direset pada awal setiap rasio. Ketiga scaler menggunakan partisi yang sama.

Nilai konfigurasi yang telah diperiksa: `N_SPLIT_CANDIDATES = 1000`, `N_REPETITIONS = 12`, dan `RANDOM_STATE_BASE = 1000`. Seed per pengulangan mengikuti `RANDOM_STATE_BASE + ratio_index * 100 + split_id`: 1101-1112 untuk 60:40, 1201-1212 untuk 70:30, dan 1301-1312 untuk 80:20. Lingkungan pengguna melaporkan scikit-learn 1.9.1.

### 2.2 Mengapa audit versi pertama gagal

Audit versi pertama menjalankan `GroupShuffleSplit(n_splits=1)` lalu mengambil kandidat pertama. Cara tersebut tidak mereplikasi proses pencarian 1.000 kandidat dan pemilihan skor minimum. Oleh karena itu, hasil rekonstruksi 822/550 untuk partisi `60:40_rep_01` tidak sama dengan ukuran eksperimen 823/549. Kegagalan ini tidak menunjukkan bahwa dataset atau CSV eksperimen rusak. Hasil audit versi pertama harus diabaikan.

Pengelompokan pada eksperimen asli juga memasukkan label `class`, sedangkan audit versi pertama membentuk grup berdasarkan empat fitur saja. V2 meniru struktur asli dengan memasukkan empat fitur dan label. Dengan demikian, perbedaan grouping juga tidak lagi dibiarkan sebagai asumsi.

### 2.3 Cara membaca hasil overlap

V2 menghitung overlap data uji antarpasangan partisi, overlap grup duplikasi, Jaccard, proporsi anggota data uji yang muncul kembali, serta irisan data uji pada satu partisi dengan data latih partisi lain. V2 juga merekam nomor kandidat terpilih, skor seleksi, jumlah kandidat yang gugur karena kelas tidak lengkap, dan jumlah kandidat yang gugur karena signature data uji sudah pernah dipilih.

Overlap data uji antarpengulangan **tidak dengan sendirinya membuktikan ketergantungan statistik**. Ketika split dibangkitkan dari seed berbeda, overlap observasi memang dapat terjadi. Namun, pengulangan tetap menggunakan dataset tetap yang sama, sehingga 36 partisi bukan 36 dataset independen dan total paparan data uji bukan jumlah observasi unik.

Ada dua aspek khusus desain ini yang perlu diperhatikan:

- Setiap partisi merupakan hasil seleksi *best-of-1000* berdasarkan ukuran split dan distribusi kelas. Jadi, partisi bukan sampel langsung yang diambil tanpa seleksi dari satu split acak.
- Algoritma menolak signature data uji yang sudah dipilih sebelumnya dalam rasio yang sama. Jika V2 menemukan kandidat yang gugur karena aturan ini, proses pemilihan partisi memiliki ketergantungan eksplisit terhadap partisi sebelumnya. Jika jumlah penolakan tersebut nol, mekanisme larangan signature tidak aktif pada kandidat yang diperiksa, tetapi hasil tetap harus dijelaskan sebagai pengulangan split yang dipilih melalui prosedur best-of-1000.

Untuk itu, independensi cluster tidak boleh diputuskan hanya dari nilai overlap. Audit harus mempertimbangkan cara generator memilih split, jumlah penolakan signature, penggunaan seed terpisah, dan sasaran inferensi. Jika sasaran inferensi adalah variasi hasil pembagian dari dataset UCI yang tetap, interpretasi harus dibatasi pada dataset tersebut. Jika sasaran inferensi adalah generalisasi ke observasi baru, bootstrap atas partisi saja tidak menangkap ketidakpastian pemilihan dataset dan diperlukan resampling unit observasi/grup atau test set eksternal.

### 2.4 Menjalankan audit v2

Tempatkan skrip `audit_partition_dependence_v2.py` pada folder `scripts/`, kemudian jalankan dari direktori utama proyek:

```bash
python scripts/audit_partition_dependence_v2.py \
  --dataset dataset/raw/banknote_authentication.csv \
  --experiments results/experiment/experiment_results.csv
```

Skrip menulis output ke folder run baru `results/partition_dependence_audit_v2/run_<timestamp>/`. Output meliputi:

- `partition_membership.csv`
- `partition_selection_diagnostics.csv`
- `pairwise_partition_overlap.csv`
- `overlap_summary_by_ratio_pair.csv`
- `reconstruction_validation.csv`
- `audit_manifest.json`

Kondisi wajib sebelum membaca overlap: seluruh 36 partisi harus berhasil direkonstruksi, ukuran setiap split harus sama dengan CSV eksperimen, dan tidak boleh ada grup duplikasi yang tersebar antara data latih dan data uji. Ukuran yang diharapkan adalah 823/549 untuk 60:40, 960/412 untuk 70:30, dan 1.098/274 untuk 80:20.

Skrip v2 telah lolos pemeriksaan sintaks dan uji unit pada data sintetis. Uji tersebut bukan pengganti eksekusi pada dataset Banknote Authentication yang sebenarnya.

## 3. Hierarki hipotesis final

Tidak ada dokumen rencana analisis atau preregistrasi bertanggal yang tersedia untuk membuktikan bahwa hierarki outcome dan pengendalian pengujian berganda sudah ditetapkan sebelum hasil dilihat. Karena itu, hierarki berikut harus disebut **penetapan final retrospektif**, bukan preregistrasi atau hipotesis a priori yang telah terdokumentasi.

### Outcome primer

Accuracy ditetapkan sebagai satu-satunya outcome primer untuk pengujian hipotesis faktor.

### Tiga keluarga hipotesis primer

1. **Efek utama normalisasi**
   - H0-A: rerata accuracy marginal ketiga metode normalisasi sama.
   - H1-A: setidaknya satu metode normalisasi memiliki rerata accuracy yang berbeda.
2. **Efek utama rasio**
   - H0-B: rerata accuracy marginal pada ketiga rasio sama.
   - H1-B: setidaknya satu rasio memiliki rerata accuracy yang berbeda.
3. **Interaksi normalisasi × rasio**
   - H0-AB: perbedaan accuracy antarmetode normalisasi tidak bergantung pada rasio.
   - H1-AB: setidaknya ada perbedaan antarmetode normalisasi yang berubah menurut rasio.

Ketiga keluarga tersebut diperlakukan sebagai co-primary untuk outcome accuracy. Pengendalian family-wise error dilakukan dengan prosedur Holm pada tiga p-value global keluarga, dengan alpha 0,05. Perbandingan pasangan hanya ditafsirkan sebagai post-hoc konfirmatori apabila keluarga yang bersangkutan lolos gerbang Holm lintas keluarga. Jika tidak, perbandingan pasangan bersifat eksploratif.

### Outcome sekunder

Macro-precision, macro-recall, macro-F1, dan training time ditetapkan sebagai outcome sekunder. Hasilnya dilaporkan secara deskriptif dan, bila uji inferensial tetap disajikan, harus diberi label eksploratif serta disertai koreksi pengujian berganda yang dinyatakan secara eksplisit. Hasil sekunder tidak menggantikan kesimpulan primer berbasis accuracy.

## 4. Rekaman analisis inferensial v4.3

- Skrip: `scripts/06_inferential_analysis_v4_3.py`.
- Perintah:

```bash
python scripts/06_inferential_analysis_v4_3.py \
  --permutations 100000 \
  --bootstraps 20000 \
  --seed 20261212
```

- Bootstrap: 20.000 replikasi.
- Permutasi sensitivitas Friedman: 100.000.
- Seed: 20261212.
- Alpha: 0,05.
- Metode: bootstrap cluster dengan statistik max-standardized-deviation (max-Z/max-T), interval simultan dari distribusi max-Z yang sama, kemudian Holm lintas tiga keluarga global.
- Catatan metode: standardisasi memakai satu simpangan baku bootstrap tetap untuk setiap kontras. Ini bukan bootstrap-t yang melakukan studentisasi ulang pada setiap replikasi, dan bukan ANOVA klasik Type II/III.
- Folder output yang tercatat: `results/inferential_analysis_v4_3/run_20261208_082304_161755`.

### Hasil global v4.3 yang tercatat

| Keluarga | p global max-T | p Holm lintas 3 keluarga | Keputusan pada 0,05 |
|---|---:|---:|---|
| Normalisasi | 0,039048 | 0,078096 | Tidak signifikan setelah Holm |
| Rasio | 0,019999 | 0,059997 | Tidak signifikan setelah Holm |
| Interaksi | 0,116894 | 0,116894 | Tidak signifikan |

Hasil sensitivitas Friedman untuk normalisasi: Q = 7,00; p permutasi = 0,052649; 100.000 permutasi. Hasil ini bukan uji primer.

Perbandingan di dalam keluarga normalisasi dan rasio yang tampak signifikan pada koreksi dalam keluarga tidak boleh diklaim sebagai temuan konfirmatori karena tidak ada keluarga yang melewati koreksi Holm lintas tiga keluarga. Seluruh hasil di atas tetap **provisional** sampai asumsi independensi cluster diperiksa.

## 5. Batasan penelitian yang wajib dilaporkan

1. Dataset UCI berisi fitur numerik hasil ekstraksi wavelet, bukan citra uang kertas. Penelitian menguji klasifikasi pada fitur yang tersedia dan tidak menguji keaslian uang dari citra kamera secara langsung.
2. Seluruh pengulangan split memakai dataset yang sama. Observasi yang sama dapat muncul kembali pada beberapa set uji. Overlap tersebut harus dilaporkan sebagai penggunaan ulang observasi, tetapi tidak dengan sendirinya membuktikan ketergantungan statistik antarhasil split. Prosedur seleksi best-of-1000 dan larangan signature identik juga perlu dipertimbangkan.
3. Jumlah cluster hanya 12 pada setiap strata rasio. Estimasi bootstrap per strata memiliki basis replikasi yang terbatas.
4. Accuracy menunjukkan ceiling effect. Pada beberapa sel, khususnya rasio 80:20, seluruh replikasi mencatat accuracy 1,00. Variasi yang tidak muncul dalam sampel tidak dapat dipulihkan oleh bootstrap biasa.
5. Uji max-Z v4.3 menggunakan simpangan baku bootstrap tetap. Prosedur ini harus dijelaskan apa adanya dan tidak disebut ANOVA klasik.
6. Data berasal dari satu dataset publik. Generalisasi ke mata uang, perangkat akuisisi, atau distribusi fitur lain belum diuji.
7. Training time dipengaruhi kondisi perangkat dan beban sistem. Metrik ini perlu ditafsirkan sebagai hasil pengukuran pada lingkungan eksperimen, bukan karakteristik komputasi universal.

## 6. Keputusan pembekuan

- **Bekukan** `06_inferential_analysis_v4_3.py` dan folder output run yang telah tercatat sebagai versi komputasi terakhir yang lolos audit internal.
- **Jangan hapus atau timpa** dataset, `experiment_results.csv`, skrip terdahulu, maupun output versi sebelumnya.
- **Jangan mengubah seed atau mengulang bootstrap untuk mengejar signifikansi.**
- **Tahan klaim generalisasi ke populasi observasi baru** sampai sasaran inferensi dan struktur sampling dijelaskan, serta ketidakpastian pada tingkat observasi ditangani. Hasil v4.3 dapat dipertimbangkan untuk sasaran variasi split pada dataset tetap setelah hasil audit v2 menunjukkan kesesuaian rekonstruksi dan frekuensi penolakan signature ditelaah. Prosedur best-of-1000 harus disebutkan sebagai bagian dari desain.
- Jika rekonstruksi overlap gagal karena ketidakcocokan ukuran split atau algoritme, gunakan skrip eksperimen asli untuk menyimpan `train_indices` dan `test_indices` untuk setiap partisi, kemudian hitung overlap dari keanggotaan aktual. Jangan memaksakan rekonstruksi.

Setelah audit overlap v2 selesai, keputusan akhir harus menyatakan apakah targetnya (a) variasi hasil dari prosedur pemilihan split best-of-1000 pada dataset tetap, atau (b) generalisasi ke populasi observasi baru. Untuk target (a), v4.3 perlu ditafsirkan dengan memperhatikan ketergantungan yang mungkin timbul dari aturan signature unik. Untuk target (b), inferensi perlu memasukkan resampling pada unit observasi/grup data atau memakai test set eksternal. Jika struktur random split tidak dapat direkonstruksi, hasil inferensial dibatasi menjadi analisis deskriptif atas variasi split.

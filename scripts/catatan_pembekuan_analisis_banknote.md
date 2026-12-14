# Catatan Audit dan Pembekuan Analisis

## Status

**Status saat dokumen ini dibuat: PEMBEKUAN KOMPUTASI v4.3, INFERENSI MASIH BERSYARAT.**

Skrip inferensial v4.3 dan output run yang tercatat dapat dibekukan sebagai rekaman analisis yang sudah dijalankan. Namun, p-value belum layak dinyatakan sebagai kesimpulan konfirmatori final sebelum independensi antarpartisi diperiksa dari keanggotaan observasi. File hasil eksperimen yang saat ini tersedia dalam percakapan tidak menyertakan indeks observasi untuk setiap split. Karena itu, overlap aktual belum dapat dihitung dari artefak yang tersedia.

## 1. Desain eksperimen yang dikunci

- Desain faktorial: 3 metode normalisasi × 3 rasio data latih:data uji.
- Normalisasi: StandardScaler, MinMaxScaler, dan RobustScaler.
- Rasio: 60:40, 70:30, dan 80:20.
- Replikasi: 12 partisi pada setiap rasio.
- Total: 9 kombinasi perlakuan, 36 partisi, dan 108 baris eksperimen.
- Satu partisi dipakai bersama oleh ketiga metode normalisasi. Ketiga hasil dalam satu partisi diperlakukan sebagai pengamatan berpasangan.
- Model: SVM kernel RBF, C=1.0, gamma="scale", class_weight=None.
- Dataset: UCI Banknote Authentication, 1.372 baris, empat fitur numerik dan satu label biner. Dataset berisi fitur hasil ekstraksi wavelet, bukan citra uang kertas.
- Split: GroupShuffleSplit dengan observasi yang memiliki empat fitur identik ditempatkan dalam grup yang sama untuk mencegah duplikasi identik tersebar antara data latih dan data uji.

Ukuran split yang tercatat:

| Rasio | Data latih | Data uji |
|---|---:|---:|
| 60:40 | 823 | 549 |
| 70:30 | 960 | 412 |
| 80:20 | 1.098 | 274 |

## 2. Audit independensi partisi

Identitas `partition_id` hanya membedakan proses pembentukan split. Dua partisi dapat memakai observasi yang sama. Overlap tersebut perlu diukur, tetapi **overlap saja tidak otomatis membuktikan bahwa hasil split saling bergantung**. Jika setiap partisi dihasilkan melalui pengacakan yang independen dan sasaran inferensi dibatasi pada variasi hasil akibat pengacakan split dari dataset tetap ini, cluster dapat diperlakukan sebagai replikasi mekanisme split, dengan syarat mekanisme pembangkit split memang independen.

Sebagai tolok ukur teoritis, jika dua set uji dipilih secara acak sederhana dari 1.372 observasi, ekspektasi ukuran irisan adalah `n_test_A × n_test_B / 1.372`. Untuk dua pengulangan pada rasio yang sama, perkiraan irisan rata-ratanya adalah:

| Rasio | Ukuran data uji | Ekspektasi irisan dua set uji | Proporsi dari satu set uji |
|---|---:|---:|---:|
| 60:40 | 549 | sekitar 220 observasi | sekitar 40% |
| 70:30 | 412 | sekitar 124 observasi | sekitar 30% |
| 80:20 | 274 | sekitar 55 observasi | sekitar 20% |

Angka tersebut hanya ekspektasi untuk pengambilan acak sederhana. Angka ini bukan hasil audit aktual. GroupShuffleSplit yang mengelompokkan duplikasi dapat menghasilkan nilai yang berbeda.

**Konsekuensi metodologis:** bootstrap v4.3 memperlakukan 12 cluster per rasio sebagai unit resampling independen. Audit harus memeriksa dua hal secara terpisah: (a) apakah setiap split benar-benar dihasilkan sebagai pengacakan terpisah, dan (b) apakah kesimpulan ditujukan pada variasi split untuk dataset UCI yang tetap atau pada generalisasi ke populasi observasi baru. Untuk sasaran pertama, overlap observasi dapat terjadi tanpa otomatis membatalkan independensi pengacakan split. Untuk sasaran kedua, 36 partisi bukan 36 sampel dataset independen. Bootstrap cluster atas partisi tidak menangkap seluruh ketidakpastian akibat pemilihan 1.372 observasi dari populasi. Generalisasi ke observasi baru memerlukan resampling pada unit observasi/grup data dengan pengulangan seluruh pipeline, atau evaluasi pada test set eksternal yang benar-benar terpisah.

Skrip audit terpisah `audit_partition_dependence.py` disertakan. Skrip tersebut merekonstruksi split dari `random_state`, memvalidasi ukuran split terhadap CSV eksperimen, lalu menghitung overlap data uji, overlap grup duplikasi, dan irisan data uji dengan data latih partisi lain. Rekonstruksi hanya sah jika logika, urutan dataset, aturan grup, versi scikit-learn, dan pembentukan random state sama dengan skrip eksperimen asli.

Jalankan dari direktori utama proyek setelah menempatkan skrip pada folder `scripts/`:

```bash
python scripts/audit_partition_dependence.py \
  --dataset dataset/raw/banknote_authentication.csv \
  --experiments results/experiment/experiment_results.csv
```

Jika lokasi dataset berbeda, sesuaikan nilai `--dataset`. Skrip membuat folder run baru dan tidak menimpa keluaran sebelumnya. Skrip juga menghentikan proses jika pola `random_state` atau ukuran split tidak cocok dengan rekonstruksi.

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
2. Pengulangan split memakai dataset yang sama. Penggunaan ulang observasi dapat menimbulkan ketergantungan antarpengulangan.
3. Jumlah cluster hanya 12 pada setiap strata rasio. Estimasi bootstrap per strata memiliki basis replikasi yang terbatas.
4. Accuracy menunjukkan ceiling effect. Pada beberapa sel, khususnya rasio 80:20, seluruh replikasi mencatat accuracy 1,00. Variasi yang tidak muncul dalam sampel tidak dapat dipulihkan oleh bootstrap biasa.
5. Uji max-Z v4.3 menggunakan simpangan baku bootstrap tetap. Prosedur ini harus dijelaskan apa adanya dan tidak disebut ANOVA klasik.
6. Data berasal dari satu dataset publik. Generalisasi ke mata uang, perangkat akuisisi, atau distribusi fitur lain belum diuji.
7. Training time dipengaruhi kondisi perangkat dan beban sistem. Metrik ini perlu ditafsirkan sebagai hasil pengukuran pada lingkungan eksperimen, bukan karakteristik komputasi universal.

## 6. Keputusan pembekuan

- **Bekukan** `06_inferential_analysis_v4_3.py` dan folder output run yang telah tercatat sebagai versi komputasi terakhir yang lolos audit internal.
- **Jangan hapus atau timpa** dataset, `experiment_results.csv`, skrip terdahulu, maupun output versi sebelumnya.
- **Jangan mengubah seed atau mengulang bootstrap untuk mengejar signifikansi.**
- **Tahan klaim generalisasi ke populasi observasi baru** sampai sasaran inferensi dan struktur sampling dijelaskan, serta ketidakpastian pada tingkat observasi ditangani. Hasil v4.3 dapat dipertahankan secara bersyarat untuk sasaran variasi split pada dataset tetap jika audit membuktikan bahwa setiap split dibangkitkan secara independen dan implementasi resampling sesuai dengan sasaran tersebut.
- Jika rekonstruksi overlap gagal karena ketidakcocokan ukuran split atau algoritme, gunakan skrip eksperimen asli untuk menyimpan `train_indices` dan `test_indices` untuk setiap partisi, kemudian hitung overlap dari keanggotaan aktual. Jangan memaksakan rekonstruksi.

Setelah audit overlap selesai, keputusan akhir harus menyatakan apakah targetnya (a) variasi akibat pengacakan split pada dataset tetap, atau (b) generalisasi ke populasi observasi baru. Untuk target (a), v4.3 dapat dipertimbangkan jika generator split per cluster memang independen. Untuk target (b), inferensi perlu memasukkan resampling pada unit observasi/grup data atau memakai test set eksternal. Jika struktur random split tidak dapat direkonstruksi, hasil inferensial dibatasi menjadi analisis deskriptif atas variasi split.

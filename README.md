# Mini Riset ANOVA: Banknote Authentication

## Deskripsi
Proyek ini mengevaluasi pengaruh metode normalisasi dan rasio pembagian data latih-uji terhadap kinerja klasifikasi dataset Banknote Authentication menggunakan Support Vector Machine (SVM) dengan kernel Radial Basis Function (RBF).

## Tujuan
1. Membandingkan StandardScaler, MinMaxScaler, dan RobustScaler.
2. Mengevaluasi rasio data latih-uji 60:40, 70:30, dan 80:20.
3. Menguji pengaruh utama normalisasi, rasio pembagian data, serta interaksi keduanya.
4. Menggunakan Accuracy sebagai respons utama, serta Macro Precision, Macro Recall, Macro F1-score, dan waktu pelatihan sebagai indikator pendamping.

## Dataset
Dataset Banknote Authentication berasal dari UCI Machine Learning Repository (Lohweg, 2012). Dataset memuat 1.372 observasi dengan empat fitur numerik: variance, skewness, curtosis, dan entropy, serta target biner class.

Sumber: https://archive.ics.uci.edu/dataset/267/banknote+authentication

## Rancangan eksperimen
- Metode normalisasi: StandardScaler, MinMaxScaler, RobustScaler.
- Rasio train-test: 60:40, 70:30, 80:20.
- Repetisi: 12 kali untuk setiap kombinasi.
- Total: 108 eksperimen.
- Klasifier: SVC kernel RBF, C=1.0, gamma='scale', class_weight=None.

## Analisis statistik
Analisis yang direncanakan mencakup statistik deskriptif, pemeriksaan asumsi, mixed factorial ANOVA, bootstrap max-T, dan Friedman permutation test. Hasil numerik harus mengacu pada berkas hasil eksperimen yang benar-benar dihasilkan oleh program.

## Struktur proyek
Struktur berikut merupakan usulan dan perlu disesuaikan dengan berkas aktual:
```text
.
├── data/
├── scripts/
├── results/
│   ├── experiment/
│   ├── descriptive/
│   └── inferential/
├── docs/
├── README.md
├── requirements.txt
└── .gitignore
```

## Instalasi
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Jalankan script sesuai urutan dan nama file aktual di direktori `scripts/`. Pastikan path dataset dan direktori keluaran sudah sesuai.

## Reproduksibilitas
Sertakan script, dataset yang boleh didistribusikan, konfigurasi, dependensi, dan hasil eksperimen yang diperlukan untuk menelusuri analisis. Jangan unggah virtual environment, token, kredensial, atau file rahasia.

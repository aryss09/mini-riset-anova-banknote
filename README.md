# Mini Riset ANOVA Banknote

**Judul penelitian:** Analisis Pengaruh Metode Normalisasi dan Rasio Data Pelatihan terhadap Kinerja Klasifikasi Keaslian Uang Kertas Menggunakan Support Vector Machine dengan Desain Faktorial.

## Struktur
- `dataset/raw/`: dataset asli.
- `dataset/processed/`: hasil audit/pemrosesan.
- `notebooks/`: eksplorasi dan analisis interaktif.
- `scripts/`: program tahapan penelitian.
- `src/`: modul Python yang digunakan bersama.
- `results/`: hasil eksperimen, analisis statistik, dan grafik.
- `reports/`: naskah laporan.
- `logs/`: catatan eksekusi.

## Menjalankan
1. Buat dan aktifkan virtual environment.
2. Instal dependensi dengan `pip install -r requirements.txt`.
3. Letakkan `banknote_authentication.csv` di `dataset/raw/`.
4. Jalankan script secara berurutan mulai dari `scripts/01_audit_dataset.py`.

**Catatan:** File dataset dan hasil analisis tidak disertakan. Isi folder hasil akan dibuat ketika pipeline dijalankan.

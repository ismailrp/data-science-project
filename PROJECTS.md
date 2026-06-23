# Daftar Project

Listing proyek data science yang ada di repo ini. Akan bertambah seiring waktu.

| # | Nama Project | Deskripsi | Status | Lokasi Utama |
|---|---|---|---|---|
| 1 | Iris Classification | Klasifikasi spesies bunga Iris dengan RandomForestClassifier + feature engineering sederhana (petal/sepal area) | Selesai (baseline) | `src/`, `notebooks/`, `models/saved_models/iris_model.pkl` |

## Cara menambah project baru

1. Tambahkan modul kode di `src/` (data, features, models, visualization sesuai kebutuhan).
2. Tambahkan notebook eksplorasi di `notebooks/` dengan prefix angka berikutnya.
3. Tambahkan/extend `config/config.yaml` atau buat file config terpisah jika project cukup berbeda.
4. Tambahkan test di `tests/`.
5. Update tabel di atas dengan baris baru.

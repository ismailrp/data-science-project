# Data Science Project

Repo ini berisi struktur standar untuk proyek data science, dengan satu
proyek contoh sederhana: **Iris Flower Classification**.

## Struktur

```
data/            # Data mentah, hasil proses, dan eksternal
notebooks/       # Notebook EDA, feature engineering, modeling, evaluation
src/             # Kode Python modular (data, features, models, visualization, utils)
models/          # Model terlatih, artifact, dan log training
reports/         # Visualisasi dan ringkasan hasil
config/          # File konfigurasi (config.yaml)
tests/           # Unit test
```

## Project: Iris Classification

Klasifikasi spesies bunga Iris menggunakan `RandomForestClassifier` dari
scikit-learn, dengan fitur tambahan `petal_area` dan `sepal_area`. Dataset
diambil langsung dari `sklearn.datasets.load_iris` (tidak butuh download
eksternal).

### Cara menjalankan

```bash
pip install -r requirements.txt

# 1. Buat dataset mentah
python -m src.data.make_dataset

# 2. Feature engineering
python -m src.features.build_features

# 3. Training model
python -m src.models.train_model

# 4. Prediksi
python -m src.models.predict_model

# 5. Visualisasi
python -m src.visualization.visualize
```

### Testing

```bash
pytest tests/
```

Lihat [PROJECTS.md](PROJECTS.md) untuk daftar proyek di repo ini.

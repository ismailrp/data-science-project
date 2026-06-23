# CLAUDE.md

Panduan untuk Claude Code saat bekerja di repo ini.

## Struktur Repo

Repo data science dengan struktur standar:

- `data/` — `raw/`, `processed/`, `external/`. Isi data diabaikan git (`.gitignore`), hanya `.gitkeep` yang ditrack.
- `notebooks/` — eksplorasi (EDA), feature engineering, modeling, evaluation. Diberi prefix angka urut.
- `src/` — kode modular: `data/`, `features/`, `models/`, `visualization/`, `utils/`. Setiap subfolder punya `__init__.py`.
- `models/` — `saved_models/`, `artifacts/`, `logs/`. Isi diabaikan git kecuali `.gitkeep`.
- `reports/` — `figures/` (hasil generate, diabaikan git) dan `summary.md`/`reports.html`.
- `config/config.yaml` — parameter project (path data, hyperparameter model, dll).
- `tests/` — unit test untuk data dan model.

Lihat [PROJECTS.md](PROJECTS.md) untuk daftar proyek yang ada.

## Konvensi

- Setiap proyek baru sebaiknya mengikuti struktur yang sama: kode di `src/`, notebook eksplorasi di `notebooks/`, config di `config/`, test di `tests/`.
- Path file/parameter dibaca dari `config/config.yaml`, jangan hardcode di kode kecuali untuk default function.
- Fungsi inti (`make_dataset`, `build_features`, `train_model`, dst.) harus bisa dipanggil baik dari notebook maupun CLI (`python -m src.xxx.yyy`), dan harus testable (terima parameter path agar mudah dites dengan `tmp_path`).
- Setelah menambah/mengubah project, update tabel di `PROJECTS.md`.

## Testing

```bash
pytest tests/
```

## Git

Operasi git (commit, push, branch, dll) dilakukan manual oleh user — jangan jalankan `git add`/`commit`/`push` kecuali diminta secara eksplisit.

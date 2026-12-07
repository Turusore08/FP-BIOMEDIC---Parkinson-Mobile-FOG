# MobileFoG Training Kit (Team Hand-Off)

Paket training **siap pakai** untuk klasifikasi Freezing of Gait (FoG) berbasis pose **30 Hz** (window 2 detik / 60 frame, stride 1 detik / 30 frame) tanpa perlu ekstraksi pose ulang.

## 1. Struktur Folder

```text
mobilefog_training_kit/
├── resources/
│   ├── data_bundle/               # Frozen 125.11 MB dataset (71 video / 6 tracker + manifest)
│   ├── artifacts_schema.json      # Kontrak struktur output & resume checkpoint
│   ├── TEMPLATE_experiment.yaml   # Template dokumentasi experiment & patch
│   └── verify_bundle.py           # Cek SHA-256 & invariant dataset
├── src/
│   ├── data_loader.py             # Loader 30Hz + mask (no zero-fill) + inner-subject split
│   ├── features.py                # Ekstraksi fitur kinematik + Freeze Index FFT + mask quality
│   ├── metrics.py                 # Evaluasi 3 level (Window OOF, Per-Patient CI, Episode/Ward)
│   ├── models_tabular.py          # LogReg, LightGBM, XGBoost, CatBoost (zero-leakage LOSO)
│   ├── models_torch.py            # CausalDilatedTCN, LightSTGCN (LB4/LB8), CausalConvGRU
│   ├── artifacts.py               # Standar penyimpanan artefak, YAML tracker & checkpoint resume
│   ├── train_pipeline.py          # Runner terpadu (Lokal / Kaggle / Colab / Modal)
│   └── modal_runner.py            # Runner cloud GPU/CPU Modal pakai akun Modal masing-masing
├── notebooks/
│   ├── 01_Train_Tabular_LOSO.ipynb
│   └── 02_Train_DeepLearning_GPU.ipynb
├── experiments/
│   ├── stage1_matrix.yaml         # Daftar antrian run Tahap 1 + pembagian assignee
│   ├── 000_setup_modal_env.yaml   # Dokumentasi baseline setup
│   └── registry.yaml              # Master index semua eksperimen
├── requirements_cpu.txt
└── requirements_gpu.txt
```

## 2. Verifikasi Data Sebelum Training

```powershell
python resources/verify_bundle.py
```

Pastikan keluar `BUNDLE_VERIFY_OK` dengan `verified_files: 10`, `clean68: 68 videos / 33 subjects`, dan `full71: 71 videos / 35 subjects`.

## 3. Cara Menjalankan Training (Pilih Salah Satu)

### Opsi A — Pakai Akun Modal Masing-Masing (Paling Cepat)
1. Install `modal` lalu login akun Modal sendiri (`modal setup`).
2. Upload bundle data sekali ke Volume akun masing-masing:
   ```powershell
   modal run src/modal_runner.py --setup-volume
   ```
3. Jalankan model tabular (CPU) atau deep learning (GPU T4):
   ```powershell
   modal run src/modal_runner.py --exp-id s1_rtmpose_m_lb4_clean_lightgbm --track rtmpose_m_lb4 --input-variant clean_causal --cohort clean68 --model lightgbm
   modal run src/modal_runner.py --exp-id s1_rtmpose_m_lb4_clean_causal_tcn --track rtmpose_m_lb4 --input-variant clean_causal --cohort clean68 --model causal_tcn --epochs 30
   ```

### Opsi B — Pakai Notebook Kaggle / Colab / Jupyter Lokal
1. Buka [01_Train_Tabular_LOSO.ipynb](notebooks/01_Train_Tabular_LOSO.ipynb) atau [02_Train_DeepLearning_GPU.ipynb](notebooks/02_Train_DeepLearning_GPU.ipynb).
2. Edit sel **KONFIGURASI EKSPERIMEN** (`EXP_ID`, `TRACK`, `INPUT_VARIANT`, `COHORT`, `MODEL`).
3. Jalankan semua sel (`Run All`). Sel terakhir otomatis men-copy file ringkas ke `experiments/results_exported/<EXP_ID>/` buat di-push ke Git.

### Opsi C — CLI Python Lokal
```powershell
python src/train_pipeline.py --exp-id s1_rtmpose_m_lb4_clean_logreg --track rtmpose_m_lb4 --input-variant clean_causal --cohort clean68 --model logreg
```

## 4. Standar Output & Resume Otomatis

Setiap run (`<EXP_ID>`) otomatis menyimpan artefak lengkap ke `runs/<EXP_ID>/` (atau `/vol/runs/<EXP_ID>/` di Modal dengan `vol.commit()`):
- **Level Eksperimen:** `config.json`, `run_status.json`, `experiment.yaml`, `patch_history.yaml`, `oof_predictions.parquet`/`.csv`, `per_fold_metrics.csv`, `metrics_summary.json`/`.csv`, plus sinkronisasi ke `experiments_registry.yaml`.
- **Level Per-Fold (`folds/fold_<sid>/`):**
  - `checkpoint_last.pt` (model, optimizer, scheduler, `epoch`, `best_metric`, RNG state — disimpan tiap epoch!)
  - `model_best.pt` atau `model_best.joblib`
  - `preprocess_state.joblib` (scaler/imputer fit ketat di `inner_train` saja)
  - `epoch_loss_log.csv` & `train.log`
  - `val_oof_preds.npz`, `test_preds.npz`, `fold_metrics.json` (DONE marker)
- **Cara Resume:** Default `--resume` (`RESUME=True`) selalu aktif. Jika proses terputus di tengah fold atau di epoch ke-$k$, jalankan ulang command yang sama persis — fold yang sudah punya `fold_metrics.json` akan di-skip, dan fold PyTorch yang belum selesai otomatis lanjut dari `checkpoint_last.pt`.

## 5. Aturan Push Hasil ke GitHub
- Cek & isi kolom `assignee` di `experiments/stage1_matrix.yaml` biar nggak dobel kerja.
- **Jangan push folder `runs/`, `.pt`, `.joblib`, atau `.parquet`** (sudah masuk `.gitignore`).
- Cukup commit file ringkas dari `experiments/results_exported/<EXP_ID>/` (`experiment.yaml`, `patch_history.yaml`, `config.json`, `metrics_summary.*`, `per_fold_metrics.csv`).

# Reproducible Experiment Artifacts Guide (66 Single Runs + 9 Ensembles)

Direktori ini berisi seluruh artefak reproduksibel dari **66 eksperimen LOSO 33-fold** (`Stage 1`, `Stage 1b`, `Blok C`) ditambah **9 OOF Ensemble** (`total 75 model`) pada cohort `clean68`, termasuk prediksi per-window, prediksi frame 30 Hz native, log training per-fold, kurva loss per-epoch, konfigurasi, serta laporan benchmark & perbandingan literatur.

---

## 1. Inventaris Artefak (GitHub-Safe, Tanpa Bobot Biner)

Total isi direktori ekspor hasil: **12.069 file (~85,4 MB)**, ukuran file tunggal terbesar **0,800 MB** (`s2_rtmpose_m_lb4_clean_mamba_causal/oof_frame_predictions.npz`), jauh di bawah batas 100 MB GitHub.

### A. Root-Level (`results_exported/`)
| File | Jumlah | Ukuran | Isi Utama |
|---|---:|---:|---|
| `BENCHMARK_66RUNS_AND_LITERATURE_COMPARISON.md` | 1 | 0.02 MB | Laporan analisis lengkap 66 run + 9 ensemble vs paper referensi & baseline tim |
| `leaderboard_summary.csv` | 1 | 0.03 MB | Ringkasan metrik raw (sebelum post-processing) untuk 66 single runs (`43` kolom) |
| `postprocess_leaderboard.csv` | 1 | 0.03 MB | Leaderboard Stage 2 nested-LOSO causal post-processing untuk seluruh `75` model (`35` kolom) |
| `postprocess_summary.json` | 1 | 0.10 MB | Detail penuh Stage 2 post-processing (75 model, termasuk mode parameter & statistik episode) |
| `experiments_registry.yaml` | 1 | 0.05 MB | Registry terpadu seluruh eksperimen |

### B. Experiment-Level (`<exp_id>/`)
| File | Jumlah | Total MB | Keterangan Skema |
|---|---:|---:|---|
| `oof_predictions.parquet` | 75 | 3.99 MB | Prediksi OOF 33-fold per-window (`8.002` baris × `10` kolom) untuk semua 66 single runs + 9 ensemble |
| `oof_predictions.csv` | 75 | 29.40 MB | Versi CSV identik dari `oof_predictions.parquet` |
| `oof_frame_predictions.npz` | 14 | 10.50 MB | Probabilitas 30 Hz native (`float32`, panjang = total frame per trial) untuk 14 model full-trial (`68` keys = `trial_name`) |
| `metrics_summary.json` | 75 | 0.24 MB | Metrik lengkap `cohorts.clean68.{window_oof, patient_level, episode_level}` (dengan 95% CI) |
| `metrics_summary.csv` | 66 | 0.06 MB | Versi tabular dari `metrics_summary.json` untuk 66 single runs |
| `postprocess_metrics.json` | 75 | 0.07 MB | Hasil nested-LOSO temporal smoothing & hysteresis (`raw_*`, `pp_*`, `prob_source`, `mode_params`) |
| `per_fold_metrics.csv` | 66 | 0.43 MB | Metrik evaluasi per-subjek held-out (`33` baris per eksperimen) |
| `config.json` | 66 | 0.06 MB | Snapshot konfigurasi model, hyperparameter, dan seed |
| `experiment.yaml` | 67 | 0.13 MB | Metadata eksperimen & status (`66` run + `p000_setup_modal_env`) |
| `patch_history.yaml` | 66 | 0.03 MB | Riwayat patch/lineage eksperimen |
| `run_status.json` | 66 | 0.02 MB | Status penyelesaian fold |

> **Catatan `oof_predictions.*`:** Kolomnya adalah `subject_id, trial_name, in_clean68, win_start, win_end, usable_flag, y_true, y_prob, y_pred, chosen_threshold`.

### C. Fold-Level (`<exp_id>/folds/fold_01` ... `fold_33/`, total `66 × 33 = 2.178` fold)
| File | Jumlah | Total MB | Keterangan Skema |
|---|---:|---:|---|
| `train.log` | 2.178 | 3.58 MB | Log training timestamped per-epoch / fold runtime |
| `epoch_loss_log.csv` | 2.178 | 4.59 MB | Kurva training per-epoch (`epoch, train_loss, val_loss, val_pr_auc, lr, elapsed_sec`) |
| `fold_metrics.json` | 2.178 | 0.98 MB | Ringkasan fold (`best_epoch`, `inner_val_pr_auc`, `chosen_threshold`, `elapsed_sec`, `test_*`) |
| `test_preds.npz` | 2.178 | 7.20 MB | Array prediksi window test fold held-out (`probs, preds, y_true, subject_id, trial_name, in_clean68`, dll.) |
| `val_oof_preds.npz` | 2.178 | 13.26 MB | Array prediksi validasi inner-LOSO fold (`probs, y_true, subject_id, chosen_threshold`) |
| `test_frame_preds.npz` | 462 | 10.61 MB | Probabilitas frame 30 Hz per trial test fold untuk 14 full-trial runs (`14 × 33 = 462`; key `prob__<trial_name>`, `chosen_threshold`) |

---

## 2. File yang Sengaja Dikecualikan dari Git (Tetap Ada di Modal Volume)

Bobot biner dan artefak checkpoint berukuran total **3.441,45 MB (~3,44 GB)** **tidak** dimasukkan ke repository Git agar tetap ringan dan aman di bawah batas ukuran file/repo GitHub:

- `folds/*/checkpoint_last.pt` (`990` file, `2.486,91 MB`)
- `folds/*/model_best.pt` (`990` file, `815,41 MB`)
- `folds/*/model_best.joblib` (`1.056` file, `136,06 MB`)
- `folds/*/preprocess_state.joblib` (`2.178` file, `3,07 MB`)

Seluruh file bobot tersebut tetap tersimpan utuh pada Modal Volume `mobilefog-classifier-vol` di direktori `/runs/` (`workspaceFAH`).

---

## 3. Contoh Kode Python untuk Membuat Chart & Analisis Ulang

### 3.1 Membaca Leaderboard & Membandingkan 75 Model
```python
import pandas as pd

raw_lb = pd.read_csv("leaderboard_summary.csv")
pp_lb = pd.read_csv("postprocess_leaderboard.csv")

print(pp_lb[[
    "exp_id", "is_ensemble", "window_pr_auc", "patient_pr_auc_mean",
    "raw_episode_f1", "pp_episode_f1", "raw_fa_per_hour", "pp_fa_per_hour", "prob_source"
]].head(15))
```

### 3.2 Plot Kurva ROC / PR, Confusion Matrix, & Per-Subject Breakdown (`oof_predictions.parquet`)
```python
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve, auc, confusion_matrix

df = pd.read_parquet("ens_s2_acausal_upper_bound/oof_predictions.parquet")
# Untuk single model atau ensemble mana pun (semua 75 direktori memilikinya)
prec, rec, _ = precision_recall_curve(df["y_true"], df["y_prob"])
fpr, tpr, _ = roc_curve(df["y_true"], df["y_prob"])
cm = confusion_matrix(df["y_true"], df["y_pred"])
print("PR-AUC:", auc(rec, prec), "ROC-AUC:", auc(fpr, tpr))
print("Confusion Matrix:\n", cm)

# Breakdown metrik per-pasien langsung dari per_fold_metrics.csv
fold_df = pd.read_csv("s1_dwpose_m_lb8_clean_catboost/per_fold_metrics.csv")
eval_subj = fold_df[fold_df["two_class_evaluable"]]
print(eval_subj[["subject_id", "roc_auc", "pr_auc", "f1", "n_pos", "n_windows"]])
```

### 3.3 Plot Timeline Probabilitas Frame 30 Hz Native (`oof_frame_predictions.npz`)
```python
import numpy as np

trial = "PDFE01_1"  # 68 trial tersedia pada 14 model full-trial (MS-TCN, MS-GCN, Mamba)
with np.load("s2_pmpose_s_lb4_clean_mamba_bi/oof_frame_predictions.npz") as fp:
    prob_30hz = fp[trial]

t_sec = np.arange(len(prob_30hz)) / 30.0
print(trial, "frames=", len(prob_30hz), "duration_sec=", round(t_sec[-1], 2))
```

### 3.4 Plot Kurva Learning Rate & Loss Training/Validasi (`epoch_loss_log.csv`)
```python
import glob
import pandas as pd

# Contoh: rata-rata kurva val_loss & val_pr_auc di 33 fold untuk MS-TCN / Mamba
dfs = []
for path in sorted(glob.glob("s2_pmpose_s_lb4_clean_mamba_bi/folds/fold_*/epoch_loss_log.csv")):
    fold_name = path.split("fold_")[-1].split("\\")[0].split("/")[0]
    d = pd.read_csv(path)
    d["fold"] = fold_name
    dfs.append(d)

curves = pd.concat(dfs, ignore_index=True)
mean_curve = curves.groupby("epoch")[["train_loss", "val_loss", "val_pr_auc"]].mean()
print(mean_curve.head(10))
```

# Mobile-FoG Benchmark Report: 66 Run LOSO (Stage 1 + Blok A/B/C), 9 Ensemble, & Perbandingan Paper Referensi

Dokumen ini merangkum seluruh hasil eksperimen klasifikasi *Freezing of Gait* (FoG) berbasis video monokular **30 Hz** pada **66 run model tunggal** (masing-masing **33-fold strict LOSO**) dan **9 OOF Ensemble** beserta *nested-LOSO causal temporal post-processing* (**75 evaluasi total**), lengkap dengan analisis per-pasien serta perbandingan *apple-to-apple* terhadap paper referensi & baseline literatur.

---

## 1. Protokol Eksperimen & Jaminan *Zero-Leakage*

- **Dataset & Kohort (`clean68`):**
  - Sumber dasar: dataset publik **Ribeiro de Souza et al. (*Frontiers in Neuroscience*, 2022)** — tugas *turning-in-place* 360° pada pasien Parkinson (35 subjek total; subset bersih terverifikasi `clean68`: **68 video**, **33 subjek** = **23 subjek dengan episode FoG** + **10 subjek FoG-free**).
  - Total frame & window: **245.069 total frame** (`243.905` frame inside IMU mask, `19,53%` frame FoG), diiris menjadi **8.002 window** berukuran **2 detik (60 frame) / stride 1 detik (30 frame)** (`1.556` window FoG = **`19,45%`**; `6.446` window Non-FoG), dengan total **163 episode FoG teranotasi**.
  - **6 pose tracker** dengan isolasi pasien **PatientLock-2Pass**: `dwpose_m_lb8` (8 titik tungkai hingga tumit/jari), `pmpose_s_lb4`, `rtmpose_m_lb4`, `dwpose_m_lb4`, `rtmpose_tiny_lb4`, dan `yolo26n_lb4` (masing-masing pada mode `clean_causal` — imputasi kausal + smoothing kausal + mask, maupun `raw_mask` tanpa zero-fill).
- **Validasi Silang Strict 33-Fold LOSO:**
  - Tiap fold (`test_sid`) menguji **1 subjek yang 100% belum pernah dilihat**.
  - **32 subjek lainnya** dipecah *subject-stratified* **80% / 20%** berdasarkan ada/tidaknya FoG (`split_inner_subjects`): **`26` train / `6` val** (saat `test_sid` subjek FoG) atau **`25` train / `7` val** (saat `test_sid` subjek FoG-free).
  - Standardizer, penentuan *quantile bias* MultiROCKET, *early stopping*, Platt calibration, dan *decision threshold* di-fit murni pada `inner_train`/`inner_val`.
  - **Pembobotan kelas (*imbalance handling*):** `scale_pos_weight` / `pos_weight` = `min(neg / pos, 10.0)` per fold (`~3.5–5.0`), atau `class_weight="balanced"` (`LogReg`).
  - **Post-Processing Temporal Kausal (Blok B, 75 evaluasi):** *trailing moving average* kausal + *dual-threshold hysteresis* + *short-gap merge* + *minimum duration filter*, diseleksi per outer fold murni dari 32 subjek lain (*strict nested-LOSO*).

---

## 2. Leaderboard Utama: 66 Run Tunggal (Stage 1 + Blok A + Blok C)

### 2.1 Pemimpin per Kategori (Seluruh 66 Single Run vs 75 Total Evaluasi)

| Kategori Metrik | Pemenang Single Run (`66`) | Skor | Pemenang Keseluruhan (`75` incl. Ensemble) | Skor |
| :--- | :--- | :---: | :--- | :---: |
| **Window PR-AUC** | `s1_dwpose_m_lb8_clean_catboost` | **0.8608** | `ens_s2_acausal_upper_bound` | **0.8811** |
| **Window ROC-AUC** | `s1_dwpose_m_lb8_clean_logreg` | **0.9357** | `ens_s2_acausal_upper_bound` | **0.9485** |
| **Window F1** | `s1_rtmpose_m_lb4_clean_catboost` | **0.7846** | `ens_s2_acausal_upper_bound` | **0.8220** |
| **Patient PR-AUC (Mean, 23 subj)** | `s2_pmpose_s_lb4_clean_mamba_bi` | **0.6270** | `ens_s2_acausal_upper_bound` | **0.6661** |
| **Patient ROC-AUC (Mean, 23 subj)** | `s1_rtmpose_m_lb4_clean_catboost` | **0.8401** | `ens_s2_causal_rtmpose_m` | **0.8654** |
| **Patient F1 (Mean, 23 subj)** | `s1_pmpose_s_lb4_clean_lightgbm` | **0.5524** | `s1_pmpose_s_lb4_clean_lightgbm` | **0.5524** |
| **Episode F1 (Raw Threshold)** | `s1_rtmpose_m_lb4_clean_catboost` | **0.5957** | `s1_rtmpose_m_lb4_clean_catboost` | **0.5957** |
| **Episode F1 (Post-Processed)** | `s1_rtmpose_m_lb4_clean_xgboost` | **0.6208** | `s1_rtmpose_m_lb4_clean_xgboost` | **0.6208** |
| **Lowest PP FA/jam (`Ep F1 >= 0.55`)** | `s1_rtmpose_m_lb4_clean_xgboost` | **22.12 / jam** | `s1_rtmpose_m_lb4_clean_xgboost` | **22.12 / jam** |

### 2.2 Top 12 Single Model (`Win PR-AUC`) & Matriks 6 Tracker

1. `s1_dwpose_m_lb8_clean_catboost` — Win PR **`0.8608`**, ROC `0.9264`, Win F1 `0.7703`, Pat PR `0.6094`, Raw→PP Ep F1 `0.5766 → 0.5837`, FA `59.7 → 50.3/jam`
2. `s1_pmpose_s_lb4_clean_catboost` — Win PR **`0.8543`**, ROC `0.9240`, Win F1 `0.7599`, Pat PR `0.5972`, Ep F1 `0.5637 → 0.5800`, FA `57.5 → 43.7/jam`
3. `s1_dwpose_m_lb8_raw_catboost` — Win PR **`0.8493`**, ROC `0.9249`, Win F1 `0.7598`, Pat PR `0.6150`, Ep F1 `0.5727 → 0.5873`, FA `54.2 → 26.0/jam`
4. `s1_dwpose_m_lb4_clean_catboost` — Win PR **`0.8480`**, ROC `0.9245`, Win F1 `0.7430`, Pat PR `0.5980`, Ep F1 `0.5649 → 0.5145`, FA `57.5 → 49.2/jam`
5. `s1_rtmpose_m_lb4_raw_catboost` — Win PR **`0.8479`**, ROC `0.9264`, Win F1 `0.7528`, Pat PR `0.6166`, Ep F1 `0.5519 → 0.5569`, FA `55.3 → 33.7/jam`
6. `s1_pmpose_s_lb4_raw_catboost` — Win PR **`0.8471`**, ROC `0.9212`, Win F1 `0.7520`, Pat PR `0.5833`, Ep F1 `0.5941 → 0.6173`, FA `53.6 → 42.6/jam`
7. `s1_rtmpose_m_lb4_clean_catboost` — Win PR **`0.8422`**, ROC `0.9221`, Win F1 **`0.7846`**, Pat PR `0.6131`, Ep F1 `0.5957 → 0.6122`, FA `47.6 → 40.4/jam`
8. `s1_rtmpose_tiny_lb4_clean_catboost` — Win PR **`0.8414`**, ROC `0.9279`, Win F1 `0.7230`, Pat PR `0.6100`, Ep F1 `0.5638 → 0.4870`, FA `60.3 → 52.0/jam`
9. `s1_dwpose_m_lb8_raw_lightgbm` — Win PR **`0.8404`**, ROC `0.9141`, Win F1 `0.7476`, Pat PR `0.6038`, Ep F1 `0.5703 → 0.5437`, FA `58.1 → 48.1/jam`
10. `s1_dwpose_m_lb8_clean_lightgbm` — Win PR **`0.8385`**, ROC `0.9344`, Win F1 `0.7356`, Pat PR `0.6025`, Ep F1 `0.5637 → 0.5509`, FA `58.1 → 39.8/jam`
11. `s1_pmpose_s_lb4_clean_logreg` — Win PR **`0.8365`**, ROC **`0.9357`**, Win F1 `0.7736`, Pat PR `0.5971`, Ep F1 `0.5270 → 0.5198`, FA `58.1 → 48.7/jam`
12. `s1_rtmpose_m_lb4_clean_logreg` — Win PR **`0.8358`**, ROC `0.9282`, Win F1 `0.7406`, Pat PR `0.5572`, Ep F1 `0.5400 → 0.5320`, FA `60.3 → 38.7/jam`

### 2.3 Evaluasi Lengkap 18 Run Blok C (`MultiROCKET` + Full-Trial `MS-TCN`, `MS-GCN`, `Mamba`)

| Run ID (`stage2`) | Sumber PP | Win PR | Win ROC | Win F1 | Bal Acc | Pat PR | Pat F1 Mean (Med) | FoG-free Spec | Ep F1 (Raw → PP) | FA/jam (Raw → PP) | Waktu |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `s2_rtmpose_m_lb4_clean_multirocket` | `win` | **0.8034** | 0.9214 | **0.7785** | **86.20%** | 0.6191 | 0.5134 (0.571) | 0.9893 | 0.5785 → **0.5949** | 55.8 → **28.8** | 2.2m |
| `s2_pmpose_s_lb4_clean_mstcn_acausal` | `nat30` | 0.8002 | **0.9306** | 0.7526 | 85.88% | 0.6211 | 0.4365 (0.348) | 0.9432 | 0.4561 → 0.4890 | 58.6 → 35.9 | 16.0m |
| `s2_pmpose_s_lb4_clean_mamba_bi` | `nat30` | 0.7922 | 0.8595 | 0.7237 | 83.53% | **0.6270** | 0.4981 (0.444) | 0.9938 | 0.4365 → 0.4815 | 109.5 → 47.0 | 46.1m |
| `s2_dwpose_m_lb8_clean_multirocket` | `win` | 0.7838 | 0.9213 | 0.7468 | 84.51% | 0.6011 | 0.5198 (0.529) | 0.9890 | 0.5555 → 0.5169 | 69.7 → 60.3 | 2.1m |
| `s2_rtmpose_m_lb4_clean_mamba_causal` | `nat30` | 0.7820 | 0.8715 | 0.7004 | 82.08% | **0.6219** | 0.4702 (0.438) | 0.9895 | 0.3886 → 0.5099 | 357.2 → 51.4 | 39.8m |
| `s2_pmpose_s_lb4_clean_mamba_causal` | `nat30` | 0.7816 | 0.8607 | 0.7079 | 82.22% | 0.5999 | 0.4616 (0.389) | 0.9884 | 0.4017 → 0.4080 | 263.7 → 57.0 | 49.8m |
| `s2_pmpose_s_lb4_clean_multirocket` | `win` | 0.7772 | 0.9155 | 0.7618 | 85.68% | **0.6201** | **0.5481 (0.611)** | 0.9836 | 0.5709 → 0.5803 | 64.7 → 44.2 | 2.1m |
| `s2_dwpose_m_lb8_clean_mamba_bi` | `nat30` | 0.7735 | 0.9098 | 0.7119 | 82.88% | 0.5941 | 0.4620 (0.507) | 0.9980 | **0.5073** → 0.4950 | 114.5 → 65.8 | 37.1m |
| `s2_pmpose_s_lb4_raw_multirocket` | `win` | 0.7702 | 0.9143 | 0.7575 | 85.21% | 0.6136 | 0.5313 (0.571) | 0.9859 | 0.5707 → **0.6014** | 60.3 → 33.7 | **1.8m** |
| `s2_rtmpose_m_lb4_clean_mstcn_acausal` | `nat30` | 0.7629 | 0.9107 | 0.7263 | 83.73% | 0.6083 | 0.4171 (0.348) | 0.9831 | 0.4593 → 0.4735 | 45.9 → 34.3 | 17.8m |
| `s2_rtmpose_m_lb4_clean_mstcn_causal` | `nat30` | 0.7487 | 0.8768 | 0.7037 | 82.77% | 0.5620 | 0.4198 (0.346) | 0.9777 | 0.4014 → 0.4686 | 187.4 → 43.1 | 17.2m |
| `s2_dwpose_m_lb8_clean_msgcn_causal` | `nat30` | 0.7458 | 0.8919 | 0.6515 | 78.23% | 0.5564 | 0.3821 (0.417) | 0.9929 | 0.4590 → 0.4954 | 174.7 → 38.2 | 55.6m |
| `s2_dwpose_m_lb8_clean_mstcn_causal` | `nat30` | 0.7385 | 0.9054 | 0.7184 | 83.68% | 0.5426 | 0.4102 (0.375) | 0.9907 | 0.3838 → 0.4008 | 197.4 → 47.6 | 17.2m |
| `s2_dwpose_m_lb8_clean_mstcn_acausal` | `nat30` | 0.7123 | 0.8814 | 0.7645 | 85.65% | 0.6122 | 0.4178 (0.350) | **1.0000** | 0.3981 → 0.4796 | 65.2 → 24.9 | 16.7m |
| `s2_pmpose_s_lb4_clean_msgcn_acausal` | `nat30` | 0.7084 | 0.8971 | 0.7012 | 81.68% | 0.6034 | 0.4416 (0.471) | 0.9992 | 0.4967 → 0.5171 | 53.6 → **18.2** | 35.3m |
| `s2_dwpose_m_lb8_clean_msgcn_acausal` | `nat30` | 0.6891 | 0.9050 | 0.7079 | 82.33% | 0.5664 | 0.4267 (0.487) | **1.0000** | 0.4705 → 0.4914 | 40.4 → 22.7 | 55.4m |
| `s2_pmpose_s_lb4_clean_mstcn_causal` | `nat30` | 0.6536 | 0.8671 | 0.7329 | 83.83% | 0.5931 | 0.4210 (0.397) | 0.9669 | 0.3982 → 0.4911 | 160.9 → 35.4 | 17.4m |
| `s2_pmpose_s_lb4_clean_msgcn_causal` | `nat30` | 0.5640 | 0.8532 | 0.5910 | 74.45% | 0.5227 | 0.3776 (0.286) | 0.9869 | 0.4293 → 0.5014 | 177.5 → 55.3 | 33.9m |

**Temuan penting dari Blok C:**
1. **`MultiROCKET` (CPU ~2 menit/run) sangat efisien & akurat di patient/episode level:** mencapai `Pat F1 = 0.5481` (median `0.611`), `Pat PR-AUC = 0.6201`, dan masuk Top 6 post-processed `Episode F1` (`0.6014` di `pmpose_s_lb4_raw`, `0.5949` dengan `FA = 28.8/jam` di `rtmpose_m`).
2. **Model full-trial (`Mamba`, `MS-TCN`, `MS-GCN`) menguasai 4 besar `Patient PR-AUC` single-model** (`0.6270` `mamba_bi`, `0.6219` `mamba_causal`, `0.6211` `mstcn_acausal`), namun **sendirian kalah di `Win PR-AUC` & `Episode F1` melawan `CatBoost`/`MultiROCKET`**. Alasannya: dataset hanya punya ~53 trial latih per fold, sehingga model sekuensial full-trial menghasilkan spike probabilitas di resolusi 30 Hz (`raw FA = 114–357/jam` sebelum post-processing, lalu dipangkas Blok B ke `18.2–65.8/jam`), sementara model 2D graf (`MS-GCN`) terpukul oleh *depth ambiguity* & *left-right crossover* saat pasien berputar 360°.
3. **Nilai terbesar Blok C muncul saat di-ensemble:** sinyal temporal panjang dari full-trial model ternyata sangat komplementer dengan fitur kinematik/spektral 2 detik (`CatBoost` + `MultiROCKET`) — lihat Section 3 di bawah.

---

## 3. Perbandingan Seluruh 9 OOF Ensembles (Stage 1 vs Stage 2)

| Ensemble | # Member & Komposisi | Win PR | Win ROC | Win F1 | Bal Acc | Pat PR [95% CI] | Pat ROC | Pat F1 (Med) | FoG-free Spec | Ep F1 (Raw → PP) | FA/jam (Raw → PP) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ens_s2_acausal_upper_bound`** | 5 (`CatBoost` + `MS-TCN acausal` ×2 + `MS-GCN acausal` + `Bi-Mamba`) | **0.8811** | **0.9485** | **0.8220** | **87.80%** | **0.6661** `[0.543,0.783]` | 0.8552 | 0.4866 (0.568) | 0.9944 | 0.4862 → 0.4726 | 26.5 → **17.7** (`-33.3%`) |
| **`ens_s2_causal_cross_top`** | 7 (Kausal lintas tracker: `CatBoost` ×3 + `MultiROCKET` + `MS-TCN` + `MS-GCN` + `Mamba`) | **0.8702** | 0.9324 | **0.8103** | **87.42%** | **0.6523** `[0.524,0.771]` | 0.8557 | 0.5066 (0.583) | 0.9929 | 0.5064 → 0.5006 | 32.6 → **23.2** (`-28.8%`) |
| **`ens_s2_causal_rtmpose_m`** | 4 (`RTMPose-M`: `CatBoost` + `MultiROCKET` + `MS-TCN causal` + `Mamba causal`) | **0.8644** | 0.9310 | 0.7944 | 86.89% | **0.6565** `[0.531,0.776]` | **0.8654** | 0.5136 (0.571) | **0.9952** | 0.5361 → 0.5048 | 41.5 → 33.2 (`-20.0%`) |
| **`ens_pmpose_s_lb4_clean`** *(S1)* | 3 (`PMPose-S`: `CatBoost` + `LGBM` + `CausalConvGRU`) | 0.8616 | 0.9411 | 0.7839 | 86.39% | 0.6215 `[0.493,0.742]` | 0.8436 | 0.5204 (**0.621**) | 0.9898 | 0.5489 → 0.5699 | 56.4 → 44.2 (`-21.6%`) |
| **`ens_s2_causal_dwpose_lb8`** | 4 (`DWPose-LB8`: `CatBoost` + `MultiROCKET` + `MS-TCN causal` + `MS-GCN causal`) | 0.8588 | 0.9394 | 0.7911 | **87.42%** | 0.6417 `[0.517,0.762]` | 0.8465 | 0.5219 (0.593) | 0.9915 | 0.5203 → 0.4734 | 41.5 → 25.4 (`-38.7%`) |
| **`ens_cross_tracker_top`** *(S1)* | 4 (S1 lintas tracker: `RTM CB` + `DW8 LGB` + `PM LGB` + `RTM GRU`) | 0.8581 | 0.9397 | **0.8043** | **87.43%** | 0.6313 `[0.503,0.752]` | 0.8554 | **0.5321** (0.615) | 0.9893 | 0.5648 → **0.5844** | 44.8 → **29.3** (`-34.6%`) |
| **`ens_dwpose_m_lb8_clean`** *(S1)* | 3 (`DWPose-LB8`: `CatBoost` + `LGBM` + `CausalConvGRU`) | 0.8574 | **0.9432** | 0.7836 | 86.12% | 0.6111 `[0.478,0.739]` | 0.8358 | 0.5046 (0.593) | 0.9893 | 0.5629 → 0.5473 | 49.2 → 48.7 (`-1.1%`) |
| **`ens_s2_causal_pmpose_s`** | 4 (`PMPose-S`: `CatBoost` + `MultiROCKET` + `MS-TCN causal` + `Mamba causal`) | 0.8529 | 0.9236 | 0.7751 | 85.18% | **0.6578** `[0.535,0.781]` | 0.8390 | 0.4915 (0.600) | 0.9929 | 0.4550 → 0.4624 | 32.6 → 28.8 (`-11.9%`) |
| **`ens_rtmpose_m_lb4_clean`** *(S1)* | 3 (`RTMPose-M`: `CatBoost` + `LGBM` + `CausalConvGRU`) | 0.8461 | 0.9353 | 0.7852 | 86.57% | 0.6241 `[0.495,0.751]` | 0.8501 | 0.5193 (0.514) | 0.9904 | 0.5621 → 0.5742 | 50.9 → 41.5 (`-18.5%`) |

**Kesimpulan Ensemble:**
- Menggabungkan `CatBoost` + `MultiROCKET` + full-trial `MS-TCN/GCN/Mamba` mencetak rekor baru di semua metrik ranking window & pasien:
  - **Mode Offline / Acausal Upper-Bound (`ens_s2_acausal_upper_bound`):** `Win PR-AUC` melonjak ke **`0.8811`** (`+0.0203` vs single terbaik), `ROC-AUC = 0.9485`, `Win F1 = 0.8220`, `Bal Acc = 87.80%`, `Pat PR-AUC = 0.6661`, dan `FA/jam = 17.7/jam`.
  - **Mode 100% Kausal / Deployable (`ens_s2_causal_cross_top` & `ens_s2_causal_rtmpose_m`):** `Win PR-AUC = 0.8702` (`Win F1 = 0.8103`, `FA = 23.2/jam`) dan `Pat ROC-AUC = 0.8654` (`Pat PR-AUC = 0.6565`, `FoG-free Spec = 99.52%`) — bahkan **satu kamera + 1 tracker tunggal `RTMPose-M` kausal** sudah mengalahkan semua ensemble Stage 1 di `Win PR-AUC` & `Pat PR/ROC-AUC`!
  - Untuk target **Episode F1 tertinggi (~`0.58–0.62`)**, `s1_rtmpose_m_lb4_clean_xgboost` (`0.6208`, `FA 22.1/jam`), `s1_pmpose_s_lb4_raw_catboost/lightgbm` (`0.6173`), `s1_rtmpose_m_lb4_clean_catboost` (`0.6122`), `s2_pmpose_s_lb4_raw_multirocket` (`0.6014`), dan `ens_cross_tracker_top` (`0.5844`) tetap paling tinggi karena ensemble Stage 2 merata-ratakan probabilitas uncalibrated antar keluarga tabular + full-trial yang memicu fragmentasi ringan pada ambang episode.

---

## 4. Analisis Per-Pasien & *Error Analysis* (Apakah Model "Gambling" / Bias ke FoG?)

- **Tidak bias ke FoG secara global:** Pada `s1_dwpose_m_lb8_clean_catboost`, prevalensi FoG asli adalah **`19,45%`** (`1.556/8.002`) dan prediksi model **`19,95%`** (`1.596/8.002`; `TP=1.214, FP=382, TN=6.064, FN=342, Spec=94,1%`). Pada `rtmpose_m_lb4_clean_catboost`: true `19,45%` vs pred **`19,83%`** (`Spec=94,5%`).
- **Kemampuan ranking per pasien sangat konsisten:** Di `dwpose_m_lb8_clean_catboost`, **21 dari 23 pasien FoG** punya **`ROC-AUC ≥ 0.70`** (`15/23` ≥ `0.80`, `9/23` ≥ `0.90`), dan pada **10 pasien FoG-free**, **6–7/10 mencapai Specificity 100%** (terendah `92,7%`). Satu-satunya `ROC < 0.60` hanyalah Subjek 7 (`0.444`), murni karena 99% window-nya (`350/354`) memang FoG (`F1`-nya sendiri **`0.966`**).
- **Kenapa `Pat F1` mean (`~0.53–0.55`) lebih rendah dibanding `Pat F1` median (`~0.61–0.66`) & `Win F1` (`~0.78–0.82`)?** Karena 6 pasien dengan error terbelah menjadi **2 pola biomekanik/kalibrasi**:
  1. **Pola A — Over-predict / Confounder berhenti sengaja & jalan lambat:** Subjek **34** (`true=24/118, pred=88–89, FP=64–66`), Subjek **21** (`true=13/354, pred=50–63, FP=42–57`), Subjek **35** (`FoG-free 0/354, FP=26–32`). Secara kinematik 2D, *voluntary stop* & *bradykinesia/shuffling* ekstrem sama-sama menjatuhkan kecepatan pergelangan kaki sehingga menyerupai *akinetic FoG*.
  2. **Pola B — Under-predict / Ketidakstabilan Threshold `inner_val`:** Threshold tiap fold (`chosen_threshold`) saat ini dipilih hanya dari ~6 subjek `inner_val` sehingga berayun ekstrem (`0.11–0.93`). Paling parah pada **Subjek 14** (`true=86/354, ROC=0.681`, tapi threshold `0.85–0.93` membuat prediksi cuma `1` → `FN=85, F1=0.023`), serta **Subjek 5** (`FN=20`) dan **Subjek 23** (`FN=10`).

---

## 5. Perbandingan Langsung dengan Paper Referensi & Benchmark

### 5.1 Vs Studi pada Dataset yang SAMA Persis (Ribeiro de Souza et al., 2022 — 35 Subjek *Turning-in-Place*)

| Studi / Sistem | Modalitas & Protokol | Angka Benchmark Paper | Posisi Hasil Kita (100% Vision-Only, Strict 33-Fold LOSO) |
| :--- | :--- | :--- | :--- |
| **ACESO** *(Singh & Biswas, arXiv 2026)* | ST-GCN + CatBoost; vision-only saat tes, **butuh distilasi dari IMU saat training** | `ROC-AUC = 0.849–0.892` (hingga **`0.910`** dgn CatBoost+IMU-distill), `Bal Acc = 82.4%–84.7%` | **Unggul tanpa IMU sama sekali:** Single `DWPose-LB8 CatBoost` **`ROC 0.926`**, Causal Ensemble **`0.932`** / Acausal **`0.949`**, **`Bal Acc 87.4%–87.8%`** |
| **SPIE Multimodal Turning-in-Place** | MediaPipe Video + IMU (35 subjek) | `AUC ~0.719` (deteksi konkuren), `~0.597` (prediksi 2s) | **Unggul `>+0.20` AUC** (`Win ROC 0.926–0.949`, `Pat ROC 0.840–0.865`) |
| **Baseline Lama Tim** (`clean_32subj_loso_oof_B_15hz.csv`, `YOLO26n`) | 32-fold LOSO: `LightGBM+FFT`, `Light_ST-GCN`, `Pure_Bi-Mamba` | Terbaik lama: `PR-AUC 0.7284`, `ROC 0.9170`, `Win F1 0.7515`, `Bal Acc 82.38%`, `Pat PR 0.565` | **Melompat di semua metrik:** `PR-AUC` **`0.8608` (single) / `0.8811` (ens)** (`+0.132` s.d. `+0.153`), `Win F1` **`0.8220` (`+0.071`)**, `Bal Acc` **`87.80%`**, `Pat PR` **`0.6661` (`+0.101`)** |

### 5.2 Vs Paper Metode Acuan Tim (Folder `docs/references/`) Saat Diadaptasi ke Domain Kita

| Paper Referensi | Metode & Domain Asli Paper | Hasil di Paper Asli | Hasil Saat Diadaptasi ke Domain Video 2D 30 Hz Kita (Strict LOSO) |
| :--- | :--- | :--- | :--- |
| **Li et al. (*Frontiers in Aging Neuroscience*, 2022)** (`Li_2022_Frontiers_FoG_smartphone_video.pdf`) | Video smartphone 2D (89 video) → pose + fitur spektral FFT + **XGBoost** (LOSO), memisahkan Walk vs Turn | **Turn-FOG:** `Sens 61.54%`, `Spec 92.59%` *(Walk-FOG: `71.43% / 85.71%`; multi-stage episode: `Sens 87.50%`, `Spec 79.82%`)* | **Transferabilitas sangat tinggi & hasil kita lebih unggul:** Di task turning penuh kita, `CatBoost` mencapai **`Sens 78.0%–79.2%`**, **`Spec 94.1%–94.5%`** (Causal Ens `78.5% / 96.3%`, Acausal Ens `78.7% / 96.9%`, `FoG-free Spec 98.9%–99.5%`). Temuan fitur terpenting (tumit/ankle 0.5–3 Hz & jarak L-R ankle/knee di Table 4 mereka) menjelaskan mengapa **`DWPose-m LB8` (dengan tumit & jari kaki) jadi tracker #1**. |
| **Filtjens et al. (*JNER*, 2022)** (`Filtjens_2021_MS_GCN_FoG.pdf`) | **Sumber adaptasi `MS-TCN` & `MS-GCN` kita:** 3D marker-based MoCap 100 Hz (>1.000 trial, 7 subjek FoG, LOSO) | Table 3: `Bi-LSTM† (window) F1@50=15.0%`, `TCN 35.8%`, `ST-GCN 46.7%`, **`MS-TCN 60.2±30.5%`**, **`MS-GCN 74.2±21.0%`** (`MCC 82.7±15.5%`); Table 4 per-subjek **`S2=31.6%` s.d. `S7=100%`** | **Temuan *domain gap* penting 3D MoCap → 2D Kamera HP Turning 360°:** Di 3D MoCap 100 Hz bersih, `MS-GCN > MS-TCN >> window`. Sebaliknya di 2D monokular 30 Hz dengan oklusi putaran, fitur kinematik-spektral eksplisit (`CatBoost` / `MultiROCKET`) + `MS-TCN` (`pat_pr 0.621`) mengungguli `MS-GCN` (`pat_pr 0.523–0.603`) akibat *depth ambiguity* & *left-right crossover* pada graf spasial 2D. Namun saat di-ensemble ke dalam `ens_s2_*`, `MS-TCN` & `MS-GCN` tetap memberi kontribusi komplementer nyata (+`0.020` Win PR-AUC). Variasi ekstrem `S2=31.6%` vs `S7=100%` (`SD ±21–30%`) di Table 4 Filtjens juga membuktikan variansi antar-pasien kita adalah sifat inheren evaluasi FoG klinis. |
| **Han et al. (*npj Digital Medicine*, 2025/2026)** (`Han_2025_npj_Digital_Medicine_smartphone_gait.pdf`) | *Main reference* tim: penilaian gait Parkinson via video smartphone (*independent test & 5-fold CV*) | Independent test `AUC = 0.87`, **`F1 = 0.806`** (`Prec 0.804`, `Rec 0.811`, `Spec 0.898`); 5-fold CV `AUC = 0.92`, `F1 = 0.82`; literatur sebelumnya `F1 ~0.77 / AUC ~0.83` | Di benchmark **strict 33-fold LOSO** deteksi FoG kita, performa kita sudah sejajar dan melampaui batas atas tersebut: **`Win F1 = 0.785` (single) / `0.810–0.822` (ensemble)**, **`Win ROC-AUC = 0.926–0.949`**, **`Spec = 94.1%–96.9%`**. |
| **Martinel et al. (2024) `SkelMamba`** (`Martinel_2024_SkelMamba_Neurological.pdf`) | Anatomically-grouped Selective State Space Model (SSM / Bi-Mamba) untuk skeleton gangguan neurologis | Mengalahkan transformer pada NTU RGB+D / NW-UCLA hingga `+3.2%` akurasi dengan kompleksitas linear | Adaptasi **`FullTrialMamba` (`mamba_causal` & `mamba_bi`)** kami membuktikan kapabilitas *patient-level ranking*: **`mamba_bi`** meraih **#1 `Patient PR-AUC` single-model (`0.6270`)** dan **`mamba_causal`** meraih **#2 (`0.6219`)** — keduanya mengungguli seluruh 48 model Stage 1 di metrik pasien, sekaligus mendongkrak ensemble Stage 2 ke `0.8811`. |

---

## 6. Rekomendasi Tahap Lanjutan & Ringkasan Biaya Komputasi Modal

### 6.1 Langkah Optimasi yang Paling Berdampak (Zero-Leakage)
1. **Stabilkan Decision Threshold & Kalibrasi Ensemble (`Stage 3`):** Pilih threshold per fold menggunakan **nested-OOF dari seluruh 32 subjek latih** (bukan dari 1 split 6–7 subjek `inner_val`), plus *logistic stacking* ringan untuk menyelaraskan skala probabilitas tabular (`CatBoost`/`MultiROCKET`) vs neural full-trial (`MS-TCN`/`MS-GCN`/`Mamba`) — berpotensi langsung menaikkan `Patient F1` (terutama menyelamatkan Subjek 14, 34, 9) dan mengangkat `Ensemble PP Episode F1` menembus `0.62+`.
2. **Normalisasi Gait Unsupervised Per-Pasien:** Menormalisasi kecepatan & amplitudo gerak terhadap kuantil *walking* pasien sendiri untuk meredam false alarm akibat *bradykinesia* / *voluntary stop* (Subjek 34, 21, 35).

### 6.2 Ringkasan Komputasi Seluruh 66 Run + Blok B (`workspaceFAH`)

| Tahap | CPU Compute | GPU Compute | Estimasi Biaya Compute* |
| :--- | :---: | :---: | :---: |
| Stage 1 (24 run) | 9.24 menit (12 run) | 128.56 menit T4 (12 run) | ~$1.64 |
| Blok A (24 run) | 47.11 menit (20 run) | 35.95 menit T4 (4 run) | ~$0.65 |
| Blok C (18 run) | 8.33 menit (4 MultiROCKET) | 332.20 menit T4 (11 run) + 122.98 menit T4/L40S (3 Mamba) | ~$6.5 – $7.5 |
| Blok B Post-Process (2×) | 1.62 menit (52 + 75 evals) | — | <$0.01 |
| **Total Kumulatif (`66` run + `2×` PP)** | **~66.3 menit** | **~619.7 menit (~10.3 GPU-jam)** | **~$9 – $10** *(dari $30 credit)* |

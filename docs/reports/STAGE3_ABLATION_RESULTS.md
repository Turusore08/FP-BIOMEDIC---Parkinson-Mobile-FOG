# Hasil ablasi koreksi dan fitur Stage 3

## Protokol dan batasan

- Kohort `clean68`: 33 subjek, 68 video, 8.002 window, 163 episode FoG. Evaluasi utama memakai LOSO per subjek; setiap fold menyisihkan satu subjek uji.
- Dua track: DWPose-M LB8 dan RTMPose-M LB4. Perbandingan utama menggunakan CatBoost; kontrol memakai Logistic Regression dan konfirmasi memakai XGBoost.
- Koreksi dibandingkan menggunakan C0 mentah, C_base, C1a, C1b, C2, C3, dan C4. Fitur diuji dengan Q-only, add-one, waterfall, dan leave-one-block-out.
- `C_base` dipilih pada kedua track menurut gate rencana; tidak ada koreksi tambahan yang memenuhi seluruh gate. Setelah C2 diperbaiki agar confidence dan imputasi ikut tertukar bersama titik, semua empat run C2 diulang sebagai `C2v3`.
- Pada FE2, rasio kecepatan tumit dan slope EMA diperbaiki; pada FE3, statistik percepatan dan spektrum kecepatan sudut telapak dilengkapi. Run yang memakai FE2/FE3 diulang dengan prefix `s3v2_`; jangan gunakan hasil awal sebelum perbaikan sebagai hasil akhir.
- `clean_causal` adalah nama varian data, **bukan jaminan sistem real-time kausal**: sebagian interpolasi dan skala berbasis seluruh video dapat memakai informasi masa depan.
- Pemilihan kandidat menggunakan skor dari subjek OOF yang sama, sehingga hasil pilihan bersifat **eksploratif**. CI bootstrap dan p-value tidak mengoreksi bias akibat mencoba banyak kandidat.
- Pascaproses temporal yang dipakai untuk gate mengambil skor OOF dari model lain yang mungkin dilatih memakai subjek uji saat ini. Karena itu metrik berawalan `PP` tidak boleh diklaim sebagai evaluasi nested yang ketat.

## Hasil fitur: kenaikan ranking vs hasil episode

| Track CatBoost | Fitur | Window PR-AUC | PP episode F1 | PP false alarm/jam |
|---|---|---:|---:|---:|
| DWPose-M LB8 | B0 | 0,8608 | 0,5837 | 50,32 |
| DWPose-M LB8 | B0 + FE2 | 0,8886 | 0,5463 | 24,33 |
| RTMPose-M LB4 | B0 | 0,8422 | 0,6122 | 40,36 |
| RTMPose-M LB4 | B0 + FE2 | 0,8865 | 0,4997 | 38,70 |

FE2 menambahkan konteks gerak beberapa window sebelumnya. Pada data ini FE2 meningkatkan PR-AUC, tetapi PP episode F1 turun, sehingga tidak lolos gate klinis yang ditetapkan. Penurunan alarm pada DWPose tidak cukup untuk lolos karena episode F1 turun lebih dari toleransi gate. Karena keterbatasan pascaproses di atas, keputusan ini bukan bukti definitif bahwa FE2 buruk secara klinis.

Bootstrap berpasangan 10.000 kali atas 33 subjek memberikan interval perubahan window PR-AUC FE2 terhadap B0 sebesar **+0,0100 sampai +0,0650** untuk DWPose dan **+0,0184 sampai +0,1013** untuk RTMPose. Ini interval eksploratif setelah seleksi kandidat, bukan konfirmasi independen.

Setelah gate dan aturan redundansi diterapkan, `FE_star` yang terpilih untuk kedua track adalah **B0**, yaitu tidak menambahkan blok FE1–FE6. Namun gate tersebut bergantung pada PP yang bukan nested ketat. FE2 tetap layak dipertimbangkan sebagai kandidat, terutama setelah pengujian threshold tambahan berikut.

## FE2 dengan threshold nested

Untuk setiap subjek uji, threshold dipilih memakai prediksi 4-fold grouped OOF dari 32 subjek lain. Tabel ini memakai hasil episode **tanpa** pascaproses temporal `PP`; karena itu angkanya tidak dapat dibandingkan langsung dengan kolom PP pada tabel sebelumnya.

| Track CatBoost | Fitur | Window F1 | Episode F1 tanpa PP | False alarm/jam tanpa PP |
|---|---|---:|---:|---:|
| DWPose-M LB8 | B0 | 0,7963 | 0,5522 | 56,95 |
| DWPose-M LB8 | B0 + FE2 | 0,8270 | 0,5963 | 33,18 |
| RTMPose-M LB4 | B0 | 0,7870 | 0,5787 | 50,32 |
| RTMPose-M LB4 | B0 + FE2 | 0,8181 | 0,5756 | 37,05 |

FE2 meningkatkan F1 gabungan window sekitar 0,031 pada kedua track. Pada DWPose, episode F1 tanpa PP juga meningkat; pada RTMPose hampir tidak berubah, sementara false alarm turun. Ini tetap eksploratif: FE2 dipilih setelah melihat hasil OOF, sehingga dibutuhkan evaluasi terpisah atau pemilihan fitur di dalam outer fold sebelum menyimpulkan generalisasi.

Hasil antar pasien tidak seragam. Rata-rata perubahan F1 pasien dua-kelas adalah −0,0356 pada DWPose dan +0,0026 pada RTMPose; uji Wilcoxon masing-masing `p=0,543` dan `p=0,910`. Angka ini tidak membuktikan semua pasien membaik. Bandingkan tiap subjek di `stage3_fe2_subject_comparison.csv`.

## Artefak

Di `mobilefog_training_kit/experiments/results_exported/stage3_ablation/`:

- `stage3_phase1_correction_leaderboard.csv`: hasil koreksi, gate, bootstrap dan Wilcoxon per subjek.
- `stage3_phase2_feature_ablation.csv`: kontrol kualitas dan kombinasi fitur.
- `stage3_top_ranking_exploratory.json`: efek FE2 dan interval perbandingan ranking.
- `stage3_targeted_error_slices.csv`: ringkasan error untuk fitur yang terpilih; B0 dipilih pada kedua track.
- `stage3_nested_threshold_stats.csv`: perubahan F1 ketika threshold dikalibrasi ulang pada inner OOF.
- `stage3_fe2_vs_baseline_nested.csv` dan `stage3_fe2_subject_comparison.csv`: perbandingan tanpa PP, termasuk hasil per subjek.
- `stage3_shap_top30_dwpose_m_lb8.csv` dan `stage3_shap_top30_rtmpose_m_lb4.csv`: SHAP CatBoost dari window subjek uji pada 33 fold; nilai SHAP menjelaskan model, bukan bukti kausal klinis.
- `stage3_ensemble_summary.json`: ensemble dengan arsitektur temporal kausal dan akausal; keduanya memakai input offline `clean_causal`, dan kalibrasi ensemble/pascaprosesnya eksploratif.
- `stage3_results_no_weights.zip`: ringkasan dan prediksi OOF dari 90 run, tanpa bobot model atau array pose mentah.

Semua output eksperimen berada pada Modal Volume `mobilefog-classifier-vol` di `/runs/`. Hasil MultiROCKET dan MS-TCN yang sudah ada digunakan kembali karena koreksi terpilih tetap `C_base`; tidak ada klaim pelatihan ulang GPU untuk kedua model tersebut pada tahap ini.

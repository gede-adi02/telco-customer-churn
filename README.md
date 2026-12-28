# 📊 Telco Customer Churn Prediction — Project UAS Pembelajaran Mesin

Proyek ini mengembangkan model *Machine Learning* untuk memprediksi risiko pelanggan telekomunikasi menghentikan langganan (*customer churn*) berdasarkan data demografi, layanan yang digunakan, masa berlangganan (*tenure*), jenis kontrak, metode pembayaran, dan riwayat tagihan.

- **Nama / NIM / Kelas**: Gede Adi Pramana / 2413231001 / IF24A
- **Mata Kuliah**: Pembelajaran Mesin (Semester V) — UHN I Gusti Bagus Sugriwa Denpasar
- **Jenis Masalah**: Klasifikasi Biner (`Churn`: `Yes=1`, `No=0`)
- **Metrik Utama**: **Recall** (meminimalkan *False Negative* / pelanggan *churn* yang terlewat)

---

## 📁 Struktur Repositori

```text
telco-customer-churn/
├── src/
│   ├── telco_preprocessing.py       # Pembersihan data, encoding, split 80:20, scaling, SMOTE
│   └── train.py                     # 5-Fold CV, RandomizedSearchCV, evaluasi & SHAP
├── outputs/
│   ├── models/                      # Model tersimpan (.pkl)
│   │   ├── logistic_regression.pkl
│   │   ├── random_forest_tuned.pkl  # (~53 MB)
│   │   └── xgboost_tuned.pkl
│   ├── figures/                     # Grafik Confusion Matrix, ROC-AUC, Feature Importance & SHAP
│   ├── best_hyperparameters.json    # Log parameter terbaik hasil tuning
│   ├── cv_baseline_results.csv      # Hasil 5-Fold Stratified Cross-Validation
│   ├── test_evaluation_summary.csv  # Ringkasan evaluasi pada data uji (1.409 baris)
│   ├── logistic_regression_odds_ratio.csv
│   ├── feature_importance_random_forest_tuned.csv
│   └── feature_importance_xgboost_tuned.csv
├── Telco-Customer-Churn.csv         # Dataset mentah (Kaggle)
├── X_train_preprocessed.csv         # Data latih hasil preprocessing + SMOTE (8.278 baris)
├── y_train_preprocessed.csv
├── X_test_preprocessed.csv          # Data uji hasil preprocessing (1.409 baris)
├── y_test_preprocessed.csv
└── requirements.txt                 # Dependensi Python
```

---

## ⚙️ Konfigurasi & Reproduksibilitas

| Parameter | Nilai | Keterangan |
|---|---|---|
| `RANDOM_STATE` | `42` | Seed untuk `train_test_split`, `SMOTE`, CV, model, dan tuning |
| Train / Test Split | `80:20` (*stratified*) | 5.634 latih (→ 8.278 setelah SMOTE) / 1.409 uji |
| Cross-Validation | `5-Fold Stratified` | Evaluasi awal & validasi `RandomizedSearchCV` |
| `N_ITER_SEARCH` | `25` | Iterasi pencarian hyperparameter (RF & XGBoost) |
| `REFIT_METRIC` | `'recall'` | Metrik acuan pemilihan hyperparameter terbaik |

---

## 🛠️ Cara Pemasangan & Menjalankan

1. **Clone Repositori**

   ```bash
   git clone https://github.com/gede-adi02/<nama-repo-uas>.git
   cd telco-customer-churn
   ```

2. **Buat & Aktifkan Virtual Environment (Disarankan)**

   - **Windows (PowerShell):**
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
   - **macOS / Linux:**
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Instal Dependensi**

   ```bash
   pip install -r requirements.txt
   ```

4. **Jalankan Pipeline (dari folder root `telco-customer-churn/`)**

   ```bash
   # Tahap 1: Preprocessing data (opsional jika CSV hasil preprocessing sudah tersedia)
   python src/telco_preprocessing.py

   # Tahap 2: Training, Cross-Validation, Tuning, Evaluasi & Simpan Model/Grafik
   python src/train.py
   ```

---

## 📈 Ringkasan Hasil Evaluasi (Data Uji — 1.409 Baris)

| Model | Recall *(Utama)* | Precision | F1-Score | ROC-AUC | Accuracy |
|---|---:|---:|---:|---:|---:|
| **Logistic Regression** *(Terbaik)* | **0.7433** | 0.5388 | **0.6247** | **0.8354** | **0.7630** |
| Random Forest (Tuned) | 0.6818 | **0.5426** | 0.6043 | 0.8275 | **0.7630** |
| XGBoost (Tuned) | 0.6765 | 0.5338 | 0.5967 | 0.8285 | 0.7573 |

---

## 📑 Dataset & Atribusi

- **Dataset**: [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) oleh Blastchar di Kaggle (7.043 baris, 21 kolom).
- **Lisensi**: Digunakan untuk keperluan edukasi dan tugas kuliah. Seluruh hak cipta data dimiliki oleh penyedia dataset di Kaggle.

import os
import json
import joblib
import warnings
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate, RandomizedSearchCV
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    classification_report,
)

warnings.filterwarnings('ignore')

# =============================================================
# KONFIGURASI GLOBAL
# =============================================================
RANDOM_STATE = 42
DATA_DIR = '.'              # Ubah ke '../' jika dijalankan dari dalam folder src/
OUTPUT_DIR = 'outputs'
FIGURES_DIR = os.path.join(OUTPUT_DIR, 'figures')
MODELS_DIR = os.path.join(OUTPUT_DIR, 'models')

# Metrik utama untuk memilih kombinasi hyperparameter terbaik pada RandomizedSearchCV.
# Sesuai Bagian 4.2, Recall adalah prioritas utama.
# Catatan: Pantau Precision & F1-Score; ubah ke 'f1' jika model terlalu banyak False Positive.
REFIT_METRIC = 'recall'
N_ITER_SEARCH = 25


def ensure_directories():
    """Membuat folder output otomatis jika belum tersedia."""
    os.makedirs(FIGURES_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)


def load_preprocessed_data(data_dir=DATA_DIR):
    """Memuat 4 file CSV hasil tahap preprocessing UTS."""
    print("=" * 60)
    print("1. MEMUAT DATASET HASIL PREPROCESSING")
    print("=" * 60)

    required_files = [
        'X_train_preprocessed.csv',
        'y_train_preprocessed.csv',
        'X_test_preprocessed.csv',
        'y_test_preprocessed.csv',
    ]
    for fname in required_files:
        fpath = os.path.join(data_dir, fname)
        if not os.path.exists(fpath):
            raise FileNotFoundError(
                f"File '{fpath}' tidak ditemukan. "
                "Jalankan telco_preprocessing.py terlebih dahulu atau sesuaikan DATA_DIR."
            )

    X_train = pd.read_csv(os.path.join(data_dir, 'X_train_preprocessed.csv'))
    y_train = pd.read_csv(os.path.join(data_dir, 'y_train_preprocessed.csv')).iloc[:, 0].astype(int)
    X_test = pd.read_csv(os.path.join(data_dir, 'X_test_preprocessed.csv'))
    y_test = pd.read_csv(os.path.join(data_dir, 'y_test_preprocessed.csv')).iloc[:, 0].astype(int)

    print(f"X_train : {X_train.shape} | Distribusi y_train: {y_train.value_counts().to_dict()}")
    print(f"X_test  : {X_test.shape} | Distribusi y_test : {y_test.value_counts().to_dict()}")
    return X_train, y_train, X_test, y_test


def build_base_models():
    """Mendefinisikan 3 algoritma baseline sesuai rancangan UTS."""
    return {
        'Logistic Regression': LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE
        ),
        'Random Forest': RandomForestClassifier(
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),
        'XGBoost': XGBClassifier(
            random_state=RANDOM_STATE,
            eval_metric='logloss',
            n_jobs=-1
        ),
    }


def run_cross_validation(models, X_train, y_train):
    """Tahap 1: Pelatihan awal & 5-Fold Stratified Cross-Validation."""
    print("\n" + "=" * 60)
    print("2. BASELINE MODEL & 5-FOLD STRATIFIED CROSS-VALIDATION")
    print("=" * 60)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        'recall': 'recall',
        'precision': 'precision',
        'f1': 'f1',
        'roc_auc': 'roc_auc',
        'accuracy': 'accuracy',
    }

    cv_rows = []
    for name, model in models.items():
        scores = cross_validate(
            model, X_train, y_train,
            cv=cv, scoring=scoring, n_jobs=-1, return_train_score=False
        )
        row = {
            'Model': name,
            'Recall_Mean': scores['test_recall'].mean(),
            'Recall_Std': scores['test_recall'].std(),
            'Precision_Mean': scores['test_precision'].mean(),
            'Precision_Std': scores['test_precision'].std(),
            'F1_Mean': scores['test_f1'].mean(),
            'F1_Std': scores['test_f1'].std(),
            'ROC_AUC_Mean': scores['test_roc_auc'].mean(),
            'ROC_AUC_Std': scores['test_roc_auc'].std(),
            'Accuracy_Mean': scores['test_accuracy'].mean(),
        }
        cv_rows.append(row)
        print(
            f"[{name}] "
            f"Recall: {row['Recall_Mean']:.4f} (±{row['Recall_Std']:.4f}) | "
            f"Precision: {row['Precision_Mean']:.4f} | "
            f"F1: {row['F1_Mean']:.4f} | "
            f"ROC-AUC: {row['ROC_AUC_Mean']:.4f}"
        )

    cv_df = pd.DataFrame(cv_rows)
    cv_path = os.path.join(OUTPUT_DIR, 'cv_baseline_results.csv')
    cv_df.to_csv(cv_path, index=False)
    print(f"[INFO] Hasil 5-Fold CV disimpan ke: {cv_path}")
    return cv_df, cv, scoring


def tune_models(base_models, X_train, y_train, cv, scoring):
    """Tahap 2: Hyperparameter Tuning Random Forest & XGBoost dengan RandomizedSearchCV."""
    print("\n" + "=" * 60)
    print(f"3. HYPERPARAMETER TUNING (RandomizedSearchCV | refit='{REFIT_METRIC}')")
    print("=" * 60)

    # Latih Logistic Regression sebagai baseline linier
    lr_model = base_models['Logistic Regression']
    lr_model.fit(X_train, y_train)
    print("[AKSI] Logistic Regression (baseline) dilatih pada seluruh data latih.")

    # Ruang pencarian hyperparameter sesuai Bagian 4.3 UTS
    param_grids = {
        'Random Forest': {
            'n_estimators': [100, 200, 300, 500],
            'max_depth': [None, 10, 15, 20, 30],
            'min_samples_split': [2, 5, 10],
        },
        'XGBoost': {
            'learning_rate': [0.01, 0.05, 0.1, 0.2],
            'n_estimators': [100, 200, 300, 500],
            'max_depth': [3, 4, 5, 6, 8],
            'subsample': [0.7, 0.8, 0.9, 1.0],
            'colsample_bytree': [0.7, 0.8, 0.9, 1.0],
        },
    }

    final_models = {'Logistic Regression': lr_model}
    best_params_log = {}

    for name, params in param_grids.items():
        print(f"\n--- Tuning {name} ({N_ITER_SEARCH} iterasi × 5 folds) ---")
        search = RandomizedSearchCV(
            estimator=base_models[name],
            param_distributions=params,
            n_iter=N_ITER_SEARCH,
            scoring=scoring,
            refit=REFIT_METRIC,
            cv=cv,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=0,
        )
        search.fit(X_train, y_train)

        tuned_name = f"{name} (Tuned)"
        final_models[tuned_name] = search.best_estimator_
        best_params_log[tuned_name] = {
            'best_params': search.best_params_,
            f'best_cv_{REFIT_METRIC}': round(float(search.best_score_), 4),
        }

        print(f"Best Params {name}: {search.best_params_}")
        print(f"Best CV {REFIT_METRIC.upper()}: {search.best_score_:.4f}")

    # Simpan model & log hyperparameter
    params_path = os.path.join(OUTPUT_DIR, 'best_hyperparameters.json')
    with open(params_path, 'w', encoding='utf-8') as f:
        json.dump(best_params_log, f, indent=4)

    for name, model in final_models.items():
        slug = name.lower().replace(' ', '_').replace('(', '').replace(')', '')
        joblib.dump(model, os.path.join(MODELS_DIR, f'{slug}.pkl'))

    print(f"\n[INFO] Seluruh model disimpan di '{MODELS_DIR}/' dan parameter di '{params_path}'.")
    return final_models


def evaluate_on_test(final_models, X_test, y_test):
    """Tahap 3a: Evaluasi akhir pada data uji independen (1.409 baris)."""
    print("\n" + "=" * 60)
    print("4. EVALUASI AKHIR PADA DATA UJI (X_test)")
    print("=" * 60)

    eval_rows = []
    predictions = {}

    for name, model in final_models.items():
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        cm = confusion_matrix(y_test, y_pred)
        tn, fp, fn, tp = cm.ravel()

        row = {
            'Model': name,
            'Recall': recall_score(y_test, y_pred),
            'Precision': precision_score(y_test, y_pred),
            'F1_Score': f1_score(y_test, y_pred),
            'ROC_AUC': roc_auc_score(y_test, y_proba),
            'Accuracy': accuracy_score(y_test, y_pred),
            'TN': int(tn),
            'FP': int(fp),
            'FN': int(fn),
            'TP': int(tp),
        }
        eval_rows.append(row)
        predictions[name] = {'y_pred': y_pred, 'y_proba': y_proba, 'cm': cm}

        print(f"\n--- {name} ---")
        print(
            f"Recall: {row['Recall']:.4f} | Precision: {row['Precision']:.4f} | "
            f"F1: {row['F1_Score']:.4f} | ROC-AUC: {row['ROC_AUC']:.4f} | "
            f"Accuracy: {row['Accuracy']:.4f}"
        )
        print(f"Confusion Matrix -> TN: {tn}, FP: {fp}, FN: {fn}, TP: {tp}")
        print(classification_report(y_test, y_pred, target_names=['No Churn (0)', 'Churn (1)']))

    eval_df = pd.DataFrame(eval_rows).sort_values(by='Recall', ascending=False)
    eval_path = os.path.join(OUTPUT_DIR, 'test_evaluation_summary.csv')
    eval_df.to_csv(eval_path, index=False)
    print(f"[INFO] Ringkasan evaluasi data uji disimpan ke: {eval_path}")
    return eval_df, predictions


def plot_diagnostics(predictions, y_test):
    """Tahap 3b: Membuat grafik Confusion Matrix & kurva ROC-AUC."""
    print("\n" + "=" * 60)
    print("5. GENERASI GRAFIK CONFUSION MATRIX & KURVA ROC-AUC")
    print("=" * 60)

    # 1. Confusion Matrix (1x3 Subplot)
    fig, axes = plt.subplots(1, len(predictions), figsize=(6 * len(predictions), 5))
    for ax, (name, res) in zip(axes, predictions.items()):
        sns.heatmap(
            res['cm'], annot=True, fmt='d', cmap='Blues', cbar=False,
            xticklabels=['Pred: No (0)', 'Pred: Yes (1)'],
            yticklabels=['Aktual: No (0)', 'Aktual: Yes (1)'],
            ax=ax
        )
        ax.set_title(f'Confusion Matrix\n{name}', fontsize=12, fontweight='bold')
        ax.set_ylabel('Label Aktual')
        ax.set_xlabel('Label Prediksi')

    plt.tight_layout()
    cm_path = os.path.join(FIGURES_DIR, 'confusion_matrices.png')
    plt.savefig(cm_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[SAVED] {cm_path}")

    # 2. Kurva ROC-AUC Perbandingan
    plt.figure(figsize=(8, 6))
    for name, res in predictions.items():
        fpr, tpr, _ = roc_curve(y_test, res['y_proba'])
        auc_val = roc_auc_score(y_test, res['y_proba'])
        plt.plot(fpr, tpr, lw=2, label=f'{name} (AUC = {auc_val:.4f})')

    plt.plot([0, 1], [0, 1], color='gray', linestyle='--', label='Random Classifier (AUC = 0.5000)')
    plt.xlabel('False Positive Rate (FPR)')
    plt.ylabel('True Positive Rate / Recall (TPR)')
    plt.title('Perbandingan Kurva ROC-AUC Ketiga Algoritma', fontsize=13, fontweight='bold')
    plt.legend(loc='lower right')
    plt.grid(alpha=0.3)
    plt.tight_layout()

    roc_path = os.path.join(FIGURES_DIR, 'roc_curves_comparison.png')
    plt.savefig(roc_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[SAVED] {roc_path}")


def analyze_interpretability(final_models, X_test, eval_df):
    """Tahap 3c: Odds Ratio (LR), Feature Importance (RF & XGB), dan nilai SHAP."""
    print("\n" + "=" * 60)
    print("6. ANALISIS INTERPRETABILITY (ODDS RATIO, FEATURE IMPORTANCE & SHAP)")
    print("=" * 60)

    feature_names = X_test.columns.tolist()

    # 1. Odds Ratio Logistic Regression (sesuai Bagian 4.1)
    lr = final_models['Logistic Regression']
    coefs = lr.coef_[0]
    odds_df = pd.DataFrame({
        'Feature': feature_names,
        'Coefficient': coefs,
        'Odds_Ratio': np.exp(coefs),
    }).sort_values(by='Odds_Ratio', ascending=False)
    odds_path = os.path.join(OUTPUT_DIR, 'logistic_regression_odds_ratio.csv')
    odds_df.to_csv(odds_path, index=False)
    print(f"[SAVED] Odds Ratio Logistic Regression -> {odds_path}")

    # 2. Feature Importance (Random Forest & XGBoost)
    tree_names = [k for k in final_models.keys() if k != 'Logistic Regression']
    fig, axes = plt.subplots(1, len(tree_names), figsize=(8 * len(tree_names), 7))
    if len(tree_names) == 1:
        axes = [axes]

    for ax, name in zip(axes, tree_names):
        model = final_models[name]
        imp_df = pd.DataFrame({
            'Feature': feature_names,
            'Importance': model.feature_importances_,
        }).sort_values(by='Importance', ascending=False)

        slug = name.lower().replace(' ', '_').replace('(', '').replace(')', '')
        imp_df.to_csv(os.path.join(OUTPUT_DIR, f'feature_importance_{slug}.csv'), index=False)

        top15 = imp_df.head(15).sort_values(by='Importance', ascending=True)
        ax.barh(top15['Feature'], top15['Importance'], color='steelblue')
        ax.set_title(f'Top 15 Feature Importance\n{name}', fontsize=12, fontweight='bold')
        ax.set_xlabel('Importance Score')

    plt.tight_layout()
    fi_path = os.path.join(FIGURES_DIR, 'feature_importance_comparison.png')
    plt.savefig(fi_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[SAVED] {fi_path}")

    # 3. SHAP Analysis pada model tree terbaik berdasarkan ROC-AUC data uji
    tree_eval = eval_df[eval_df['Model'].isin(tree_names)].sort_values(by='ROC_AUC', ascending=False)
    best_tree_name = tree_eval.iloc[0]['Model']
    best_tree_model = final_models[best_tree_name]
    print(f"\n[AKSI] Menghitung SHAP untuk model tree terbaik (ROC-AUC): {best_tree_name}")

    try:
        import shap
        explainer = shap.TreeExplainer(best_tree_model)
        shap_values = explainer.shap_values(X_test)

        # Normalisasi output lintas versi SHAP & jenis model (2D, 3D, atau list)
        if isinstance(shap_values, list):
            shap_values_churn = shap_values[1]
        elif getattr(shap_values, 'ndim', 2) == 3:
            shap_values_churn = shap_values[:, :, 1]
        else:
            shap_values_churn = shap_values

        slug = best_tree_name.lower().replace(' ', '_').replace('(', '').replace(')', '')

        # SHAP Beeswarm Summary Plot
        plt.figure()
        shap.summary_plot(shap_values_churn, X_test, max_display=15, show=False)
        plt.title(f'SHAP Summary Plot (Dampak Fitur terhadap Churn)\n{best_tree_name}', pad=15)
        beeswarm_path = os.path.join(FIGURES_DIR, f'shap_summary_{slug}.png')
        plt.savefig(beeswarm_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"[SAVED] {beeswarm_path}")

        # SHAP Bar Plot (Rata-rata nilai absolut SHAP)
        plt.figure()
        shap.summary_plot(shap_values_churn, X_test, plot_type='bar', max_display=15, show=False)
        plt.title(f'SHAP Global Feature Importance\n{best_tree_name}', pad=15)
        bar_path = os.path.join(FIGURES_DIR, f'shap_bar_{slug}.png')
        plt.savefig(bar_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"[SAVED] {bar_path}")

    except ImportError:
        print("[PERINGATAN] Library 'shap' belum terinstal. Jalankan: pip install shap")
    except Exception as e:
        print(f"[PERINGATAN] Gagal membuat grafik SHAP: {e}")


def main():
    ensure_directories()
    X_train, y_train, X_test, y_test = load_preprocessed_data(DATA_DIR)
    base_models = build_base_models()
    _, cv, scoring = run_cross_validation(base_models, X_train, y_train)
    final_models = tune_models(base_models, X_train, y_train, cv, scoring)
    eval_df, predictions = evaluate_on_test(final_models, X_test, y_test)
    plot_diagnostics(predictions, y_test)
    analyze_interpretability(final_models, X_test, eval_df)

    print("\n" + "=" * 60)
    print("PIPELINE UAS SELESAI")
    print("=" * 60)
    print(f"Semua laporan CSV/JSON, model (.pkl), dan grafik (PNG) tersimpan di folder '{OUTPUT_DIR}/'.")


if __name__ == '__main__':
    main()
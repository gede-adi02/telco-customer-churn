import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

def run_preprocessing(file_path='Telco-Customer-Churn.csv'):
    print("="*60)
    print("1. MEMUAT DATASET & PEMERIKSAAN AWAL")
    print("="*60)
    try:
        df = pd.read_csv(file_path)
        print(f"Dataset berhasil dimuat. Ukuran: {df.shape[0]} baris, {df.shape[1]} kolom.")
    except FileNotFoundError:
        print(f"File '{file_path}' tidak ditemukan di direktori saat ini.")
        return

    # ---------------------------------------------------------
    # BUKTI SEBELUM PREPROCESSING
    # ---------------------------------------------------------
    print("\n--- BUKTI SEBELUM PREPROCESSING ---")
    print(f"Shape Data Awal              : {df.shape}")
    print(f"Kolom 'customerID' Ada?      : {'customerID' in df.columns}")
    print(f"Tipe Data 'TotalCharges'     : {df['TotalCharges'].dtype}")
    print(f"Spasi Kosong 'TotalCharges'  : {(df['TotalCharges'] == ' ').sum()} baris")
    print("Distribusi Target Churn Awal :")
    print(df['Churn'].value_counts())

    # ---------------------------------------------------------
    # 2. DATA CLEANING & MISSING VALUE HANDLING
    # ---------------------------------------------------------
    print("\n" + "="*60)
    print("2. DATA CLEANING & PENANGANAN MISSING VALUE")
    print("="*60)
    
    # Hapus customerID tanpa inplace=True
    if 'customerID' in df.columns:
        df = df.drop(columns=['customerID'])
        print("[AKSI] Kolom 'customerID' berhasil dihapus.")

    # Konversi TotalCharges & Imputasi Median dengan penugasan langsung (=)
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'].replace(' ', np.nan), errors='coerce')
    median_val = df['TotalCharges'].median()
    df['TotalCharges'] = df['TotalCharges'].fillna(median_val)
    print(f"[AKSI] 'TotalCharges' dikonversi ke float64 & missing value diisi median ({median_val:.2f}).")

    print("\n--- BUKTI SESUDAH DATA CLEANING ---")
    print(f"Shape Data Setelah Drop ID   : {df.shape}")
    print(f"Tipe Data TotalCharges       : {df['TotalCharges'].dtype}")
    print(f"Nilai Null TotalCharges      : {df['TotalCharges'].isnull().sum()}")

    # ---------------------------------------------------------
    # 3. TRANSFORMASI FITUR (ENCODING)
    # ---------------------------------------------------------
    print("\n" + "="*60)
    print("3. FEATURE ENCODING (LABEL & ONE-HOT ENCODING)")
    print("="*60)
    
    # Target Encoding
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
    print("[AKSI] Target 'Churn' dikonversi ke biner (Yes=1, No=0).")

    X = df.drop(columns=['Churn'])
    y = df['Churn']

    # One-Hot Encoding Fitur Kategorikal
    categorical_cols = X.select_dtypes(include=['object', 'category', 'str']).columns.tolist()
    X_encoded = pd.get_dummies(X, columns=categorical_cols, drop_first=True, dtype=int)
    print(f"[AKSI] One-Hot Encoding diterapkan pada {len(categorical_cols)} kolom kategorikal.")

    print("\n--- BUKTI SESUDAH ENCODING ---")
    print(f"Jumlah Kolom Sebelum Encoding : {X.shape[1]}")
    print(f"Jumlah Kolom Sesudah Encoding : {X_encoded.shape[1]}")

    # ---------------------------------------------------------
    # 4. STRATIFIED TRAIN-TEST SPLIT (80:20)
    # ---------------------------------------------------------
    print("\n" + "="*60)
    print("4. STRATIFIED TRAIN-TEST SPLIT (80:20)")
    print("="*60)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_encoded, y, test_size=0.20, random_state=42, stratify=y
    )

    print("\n--- BUKTI HASIL PEMBAGIAN DATA ---")
    print(f"Jumlah Data Latih (X_train) : {X_train.shape[0]} baris ({X_train.shape[0]/len(df)*100:.1f}%)")
    print(f"Jumlah Data Uji (X_test)   : {X_test.shape[0]} baris ({X_test.shape[0]/len(df)*100:.1f}%)")
    print("Rasio Kelas Target Latih   :")
    print(y_train.value_counts(normalize=True).rename({0: 'No (0)', 1: 'Yes (1)'}))

    # ---------------------------------------------------------
    # 5. FEATURE SCALING (STANDARD SCALER)
    # ---------------------------------------------------------
    print("\n" + "="*60)
    print("5. FEATURE SCALING (STANDARD SCALER)")
    print("="*60)
    
    scaler = StandardScaler()
    num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']

    print("--- BUKTI SEBELUM SCALING (Data Latih) ---")
    print(X_train[num_cols].describe().T[['mean', 'std', 'min', 'max']])

    # Mencegah SettingWithCopyWarning
    X_train = X_train.copy()
    X_test = X_test.copy()

    X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
    X_test[num_cols] = scaler.transform(X_test[num_cols])

    print("\n--- BUKTI SESUDAH SCALING (Data Latih) ---")
    print(X_train[num_cols].describe().T[['mean', 'std', 'min', 'max']])

    # ---------------------------------------------------------
    # 6. PENANGANAN IMBALANS KELAS (SMOTE)
    # ---------------------------------------------------------
    print("\n" + "="*60)
    print("6. CLASS IMBALANCE HANDLING (SMOTE)")
    print("="*60)
    
    print("--- BUKTI SEBELUM SMOTE (Data Latih) ---")
    print(y_train.value_counts().rename({0: 'No (0)', 1: 'Yes (1)'}))

    smote = SMOTE(random_state=42)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

    print("\n--- BUKTI SESUDAH SMOTE (Data Latih) ---")
    print(y_train_resampled.value_counts().rename({0: 'No (0)', 1: 'Yes (1)'}))

    # ---------------------------------------------------------
    # 7. MENYIMPAN HASIL PREPROCESSING
    # ---------------------------------------------------------
    print("\n" + "="*60)
    print("7. MENYIMPAN HASIL PREPROCESSING")
    print("="*60)
    
    X_train_resampled.to_csv('X_train_preprocessed.csv', index=False)
    y_train_resampled.to_csv('y_train_preprocessed.csv', index=False)
    X_test.to_csv('X_test_preprocessed.csv', index=False)
    y_test.to_csv('y_test_preprocessed.csv', index=False)
    
    print("[SELESAI] Data berhasil diproses dan disimpan ke file CSV:")
    print(" - X_train_preprocessed.csv")
    print(" - y_train_preprocessed.csv")
    print(" - X_test_preprocessed.csv")
    print(" - y_test_preprocessed.csv")

if __name__ == '__main__':
    run_preprocessing('Telco-Customer-Churn.csv')
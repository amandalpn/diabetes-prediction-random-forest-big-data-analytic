# Prediksi Diabetes dengan Random Forest & Web App

Studi kasus Big Data Analytics untuk memprediksi risiko diabetes menggunakan algoritma **Random Forest Classifier** pada dataset `diabetes_prediction_dataset.csv`, dilengkapi dengan antarmuka web interaktif berbasis **FastAPI**.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/amandalpn/diabetes-prediction-random-forest-big-data-analytic/blob/main/diabetes_random_forest.ipynb)

## Fitur Utama

1. **Notebook Analisis & Pemodelan (`diabetes_random_forest.ipynb`)**
   - Exploratory Data Analysis (penghapusan 3.854 baris duplikat, visualisasi univariat, bivariat, dan multivariat).
   - Analisis korelasi dan penyederhanaan kategori `smoking_history`.
   - Penanganan class imbalance dengan **SMOTE** dan **RandomUnderSampler**, serta tuning hyperparameter menggunakan `GridSearchCV`.
   - Evaluasi performa model (akurasi sekitar **94.9%**) dan analisis Feature Importance (`HbA1c_level` dan `blood_glucose_level` sebagai faktor utama).

2. **Aplikasi Web Interaktif (`app.py` + `static/`)**
   - Form skrining klinis 8 parameter (gender, usia, BMI, riwayat merokok, HbA1c, glukosa darah, hipertensi, penyakit jantung) beserta preset contoh (`Low Risk`, `Borderline`, `High Risk`).
   - Estimasi probabilitas risiko beserta klasifikasi (`Low Risk`, `Moderate Risk`, `Elevated Risk`) dan penjelasan faktor klinis utama.
   - Ringkasan metrik validasi model dan grafik Feature Importance secara langsung.

## Struktur Repositori

```text
diabetes-prediction-random-forest-big-data-analytic/
├── artifacts/
│   ├── model_metrics.json
│   └── model_pipeline.joblib
├── static/
│   ├── app.js
│   ├── index.html
│   └── styles.css
├── .gitignore
├── README.md
├── app.py
├── diabetes_prediction_dataset.csv
├── diabetes_random_forest.ipynb
├── requirements.txt
├── test_app.py
└── train_model.py
```

## Cara Menjalankan Aplikasi Web di Lokal

1. Clone repositori ini:
   ```bash
   git clone https://github.com/amandalpn/diabetes-prediction-random-forest-big-data-analytic.git
   cd diabetes-prediction-random-forest-big-data-analytic
   ```
2. Buat virtual environment dan install dependensi:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```
3. (Opsional) Latih ulang dan ekspor model:
   ```bash
   python train_model.py
   ```
4. Jalankan server FastAPI:
   ```bash
   uvicorn app:app --reload
   ```
5. Buka `http://127.0.0.1:8000` di browser Anda.

## Menjalankan Unit Test

```bash
pytest test_app.py -v
```

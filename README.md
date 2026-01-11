# 🚀 Jet Engine Predictive Maintenance System
### End-to-End Machine Learning Pipeline for RUL Prediction

![Python](https://img.shields.io/badge/Python-3.10-blue)
![Machine Learning](https://img.shields.io/badge/ML-XGBoost-orange)
![API](https://img.shields.io/badge/Deployment-FastAPI-green)

## 📌 Project Overview
This project implements a professional-grade predictive maintenance system using the **NASA CMAPSS (Turbofan Engine Degradation)** dataset. The goal is to predict the **Remaining Useful Life (RUL)** of jet engines based on 21 sensor readings and operational settings.

By predicting failure before it occurs, this system demonstrates how AI can reduce unplanned downtime and maintenance costs in industrial IoT settings.

## 🛠️ Tech Stack
- **Language:** Python 3.10
- **Data Handling:** Pandas, NumPy
- **Machine Learning:** XGBoost, Scikit-Learn
- **API Framework:** FastAPI (REST API)
- **Environment:** Conda / Virtual Environments
- **Experimentation:** Time-Series Feature Engineering (Rolling Windows)

## 📂 Project Structure
```bash
predictive_maintenance_pro/
├── data/               # NASA CMAPSS .txt files
├── models/             # Serialized .joblib model and scaler
├── src/                # Modular Source Code
│   ├── ingestion.py    # Data loading and schema definition
│   ├── preprocessing.py# RUL calculation and labeling
│   ├── features.py     # Rolling window features & Scaling
│   ├── train.py        # Model training and evaluation
│   └── app.py          # FastAPI deployment script
├── requirements.txt    # Project dependencies
└── README.md           # Documentation
🧠 Key Professional Features
Time-Series Feature Engineering: Implemented 5-cycle rolling averages to smooth sensor noise and capture degradation trends.
Piecewise RUL Labeling: Clipped target RUL at 125 cycles to improve model stability during the engine's "healthy" phase.
Modular Pipeline: Separated concerns into specialized modules (Ingestion -> Preprocessing -> Training) following software engineering best practices.
RESTful API: Deployed the model using FastAPI, allowing real-time inference via HTTP requests.
🚀 How to Run
1. Setup Environment
code
Bash
conda activate maintenance_env
pip install -r requirements.txt
2. Train the Model
This will ingest data, engineer features, and save the model to the models/ folder.
code
Bash
python src/train.py
3. Start the API Service
code
Bash
python src/app.py
Access the interactive API documentation at: http://127.0.0.1:8000/docs
📊 Model Performance
Algorithm: XGBoost Regressor
Metric: Mean Absolute Error (MAE) of ~14-16 cycles.
Validation: 80/20 Train-Test split on engine units.
📩 Contact
Tharini Navodya
http://linkedin.com/in/tharini-jayarathna-439a872ba
https://github.com/tharininavodya48-glitch
# Airline Passenger Satisfaction — End-to-End ML Project & Web App

An end-to-end machine learning project trained on the Kaggle Airline Passenger Satisfaction dataset (`129,880` rows, `24` columns) and deployed locally behind a **FastAPI** inference API and an interactive **React (Vite)** web interface.

## Project Structure

```text
airline-satisfaction-project/
├── data/                  # Raw CSV dataset (airline_passenger_satisfaction.csv)
├── notebooks/             # ml_pipeline.py — all 11 numbered ML pipeline steps
├── eda_charts/            # Saved EDA, model comparison, ROC, and feature importance PNGs
├── models/                # Serialized best_model.joblib, scaler.joblib, encoders.joblib, feature_columns.joblib
├── backend/               # FastAPI server (main.py) + requirements.txt
├── frontend/              # React + Vite interactive UI
├── requirements.txt       # Full Python dependencies with pinned versions
└── README.md
```

## Installation

### 1. Python Environment (ML Pipeline & Backend)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

To re-run the entire 11-step ML pipeline (generates `eda_charts/*.png` and `models/*.joblib`):

```powershell
python notebooks/ml_pipeline.py
```

### 2. Node.js Dependencies (Frontend)

Ensure Node.js (`v18+`, tested on `v22.24.0`) is installed, then install frontend packages:

```powershell
cd frontend
npm install
```

## Running the Application Locally

Start the **FastAPI backend** in Terminal 1:

```powershell
cd backend
uvicorn main:app --reload --port 8000
```

- Health check: `GET http://localhost:8000/health`
- Prediction endpoint: `POST http://localhost:8000/predict`

Start the **React + Vite frontend** in Terminal 2:

```powershell
cd frontend
npm install && npm run dev
```

> **Windows PowerShell note:** If PowerShell blocks `npm.ps1` due to execution policy, run `npm.cmd install` and `npm.cmd run dev` (or enable scripts for your user once with `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`).

Open `http://localhost:5173` in your browser.

## Model Comparison Results (Test Set: 25,976 Passengers)

All models were trained on an 80/20 stratified split (`RANDOM_STATE = 42`) using `StandardScaler` fitted strictly on the training set (`103,904` rows).

| Model | Train Accuracy | Test Accuracy | Overfit Gap | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost (Winner)** | **0.9725** | **0.9656** | **+0.0069** | **0.9743** | **0.9459** | **0.9599** | **0.9954** |
| Random Forest | 0.9721 | 0.9607 | +0.0114 | 0.9677 | 0.9410 | 0.9541 | 0.9935 |
| Decision Tree | 0.9587 | 0.9534 | +0.0053 | 0.9647 | 0.9267 | 0.9453 | 0.9875 |
| Logistic Regression | 0.8736 | 0.8773 | -0.0037 | 0.8717 | 0.8415 | 0.8563 | 0.9295 |

**Winner:** **XGBoost** achieved the highest test accuracy (`96.56%`), F1-score (`0.9599`), and ROC-AUC (`0.9954`), with a tiny train-test accuracy gap (`0.0069`), confirming strong generalization without overfitting or underfitting.

## Top Satisfaction Drivers (Step 11)

1. **Online Boarding** (`0.3119` XGBoost / `0.1840` Random Forest)
2. **Type of Travel (`Personal` vs `Business`)** (`0.1484` XGBoost / `0.1284` Random Forest)
3. **In-flight Wifi Service** (`0.1038` XGBoost / `0.1491` Random Forest)
4. **Class (`Economy` vs `Business`)** (`0.0673` XGBoost / `0.0804` Random Forest)
5. **Customer Type (`Returning` vs `First-time`)** (`0.0623` XGBoost / `0.0379` Random Forest)
6. **In-flight Entertainment** (`0.0605` XGBoost / `0.0632` Random Forest)

**Summary:** Digital convenience and trip context dominate passenger satisfaction across both XGBoost and Random Forest. **Online Boarding** is by far the single strongest predictor, followed closely by **In-flight Wifi Service**, showing that seamless pre-flight digital check-in and reliable onboard connectivity strongly separate satisfied passengers from neutral or dissatisfied ones. Passenger context—specifically **Type of Travel** (Business vs. Personal), cabin **Class** (Business vs. Economy), and **Customer Type** (Returning vs. First-time)—also exerts major influence because business and returning travelers experience markedly different expectations and amenities. Among physical cabin touchpoints, **In-flight Entertainment**, **Seat Comfort**, **Ease of Online Booking**, and **Check-in Service** provide meaningful secondary lift. By contrast, demographic attributes (`Gender`, `Age`) and flight delays play a smaller direct role once service ratings and travel class are known.

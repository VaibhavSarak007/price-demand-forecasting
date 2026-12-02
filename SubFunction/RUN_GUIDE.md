# Price Estimation & Demand Forecasting

A machine-learning web app that **estimates a product's price** and **forecasts its demand**
using regression models, built on the two retail datasets of this project.

## Quick start (Windows)

First install **Python 3.10 or newer** from https://www.python.org/downloads/windows/
(tick **"Add python.exe to PATH"** during install). Then:

| App | One-time setup | Start the app |
|---|---|---|
| **Desktop app** (`Demo.py`) | double-click `setup_desktop.bat` | double-click `run_desktop.bat` |
| **Web app** (Streamlit, `app.py`) | double-click `setup_streamlit.bat` | double-click `run_streamlit.bat` |

- Each setup takes about 3–5 minutes the first time and needs internet (it creates the
  `venv` environment, installs packages, prepares the dataset and trains the models).
- Both apps share the same `venv` and the same trained models, so you can set up one or both.
- **Desktop app:** Browse Excel/CSV File → pick a file from the `Dataset` folder → choose a
  row → **Predict Sequence**. It shows predicted demand and price next to the actual values.
- **Web app:** opens in the browser at http://localhost:8501

Manual way (cmd):
```cmd
cd /d "C:\path\to\CODE - 28-09-2026"
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt      :: both apps
python generate_dummy_data.py
python train.py --if-needed
python Demo.py            :: desktop app
streamlit run app.py      :: web app (optional)
```

## Desktop app (Demo.py)

The original CustomTkinter window. Its prediction now uses the trained regression models
(`saved_models`) in place of the old deep-learning model file, which was empty.

## Web app pages (Streamlit)

Choose the **dataset** in the left sidebar; every page follows it.

| Page | What it shows |
|---|---|
| 🏠 Dashboard | Key numbers, model accuracy, monthly demand & price, category charts |
| 🗓️ Date-wise Forecast | Pick store/product and a **date range** → price & demand forecast for every date, updated automatically |
| 📊 Data Explorer | Filter by category and dates; trends, distributions, correlation heatmap |
| 🤖 Model Comparison | MAE, RMSE, MAPE and R² of all 4 models, actual vs predicted, top features |
| 📁 Batch Prediction | Upload a CSV and download predictions for every row |

**How the date-wise forecast works**
- Dates **inside** the dataset period use the recorded data, so the predictions are shown
  next to the **actual** values and an accuracy figure is calculated.
- Dates **after** the dataset ends are filled in automatically from the product's recent
  history (recent averages, the usual season, weather and holidays for that month).
- **What-if scenario** (optional): change discount, promotion, competitor price, weather or
  customer traffic and the forecast updates instantly.
- Results: summary cards (average price, total demand, estimated revenue, peak day),
  forecast chart, table with CSV download, and the inputs used for each date.
- A **manual prediction** form is also available at the bottom of the page.

## Method

1. **Preprocessing & feature extraction**: date → day, week, month, year, weekend and
   peak-season features; average competitor price; one-hot encoding of categorical columns
   and scaling of numeric columns.
2. **Models**: Linear Regression, Decision Tree, Random Forest, Gradient Boosting.
3. **Evaluation**: time-ordered split, so the last 20% of the data (by date) is the test set.
   Metrics: MAE, RMSE, MAPE, R².
4. The model with the **highest R²** is saved for each task and used for prediction.
5. **Prediction**: price is predicted first, and the predicted price is then used to
   forecast demand.

| Dataset | Price target | Demand target |
|---|---|---|
| Dataset 1 – Retail Store Inventory (daily) | `Price` | `Demand Forecast` |
| Dataset 2 – Retail Price Optimization (monthly) | `unit_price` | `qty` |

Columns that would leak the answer (for example `total_price = unit_price × qty`) are left
out of the model inputs.

## Dataset

`Dataset/` contains **dummy (synthetic) data** made by `generate_dummy_data.py`.
It has the same columns as the original Kaggle datasets:

- Dataset 1: https://www.kaggle.com/datasets/anirudhchauhan/retail-store-inventory-forecasting-dataset
- Dataset 2: https://www.kaggle.com/datasets/suddharshan/retail-price-optimization

To use the real data, download it and replace these files (keep the same names):
```
Dataset\Dataset1\retail_store_inventory.csv
Dataset\Dataset2\retail_price.csv
```
Then run `python train.py` again, or click **Retrain models** in the app.

## Files added for this app

| File | Purpose |
|---|---|
| `app.py` | Streamlit web app |
| `train.py` | Trains and compares the models |
| `SubFunction/RegressionModels.py` | Preprocessing, models, evaluation, prediction |
| `SubFunction/Forecast.py` | Date-wise automatic forecast |
| `generate_dummy_data.py` | Creates the dummy dataset |
| `requirements.txt` | Python packages for both apps |
| `requirements_desktop.txt` / `requirements_streamlit.txt` | Packages for each app |
| `setup_desktop.bat` / `run_desktop.bat` | Set up / start the desktop app (`Demo.py`) |
| `setup_streamlit.bat` / `run_streamlit.bat` | Set up / start the web app (`app.py`) |
| `saved_models/` | Trained models (created by `train.py`) |

`Demo.py` was changed only to use the regression models for prediction. `Main.py` was not changed.

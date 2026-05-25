# Grid Deviation Prediction System

**Grid Deviation Prediction ML Model** [Live](https://customer-transaction-marketing-anal.vercel.app/) [GitHub](https://github.com/ishikarao/Customer-Transaction-Marketing-Analytics) (2025)

*Python, TensorFlow, Scikit-learn, Power BI, Streamlit*

- Built ML model achieving **99.6% accuracy** using **22+ engineered features**, developed Power BI and Streamlit dashboards, and secured **2nd Place** at **DeepDataHack 2025**.

AI-powered Flask app that predicts power grid deviation (MW) from uploaded CSV data and shows results in a simple dashboard.

## What is in this repo

- `app.py`: Flask API + prediction pipeline
- `dashboard.html`: Frontend dashboard UI
- `model.ipynb`: Feature engineering, training, and evaluation workflow
- `training.csv`, `test.csv`, `evaluation.csv`, `submission.csv`: Sample datasets
- `graphs/`: Saved plots/figures

## Features

- Ensemble model predictions (LightGBM, XGBoost, Random Forest, Gradient Boosting)
- Feature engineering pipeline documented in `model.ipynb`
- Engineered time and capacity features
- Risk classification (low/medium/high)
- CSV upload + downloadable results

## Feature engineering (from model.ipynb)

The training notebook and the API use the same feature engineering logic. The main engineered features are:

- Date parsing: `Date` is converted to datetime for time-based features.
- Calendar features: `Year`, `Month`, `Day`, `DayOfWeek`, `Quarter`, `WeekOfYear`, `DayOfYear`.
- Flags: `IsWeekend`, `IsMonthStart`, `IsMonthEnd`, `IsQuarterStart`, `IsQuarterEnd`.
- Cyclical encodings: `Month_Sin`, `Month_Cos`, `Day_Sin`, `Day_Cos`, `DayOfWeek_Sin`, `DayOfWeek_Cos`.
- Season mapping: `Season` bucketed from month (winter/spring/summer/fall).
- Ratio features:
	- `Maintenance_Ratio` = Total Cap. Under Maintenace / Monitored Cap.
	- `Planned_Ratio` = Planned Maintanence / Monitored Cap.
	- `Forced_Ratio` = Forced Maintanence / Monitored Cap.
	- `Programme_vs_Actual` = Programme / Actual
	- `Utilization_Rate` = Actual / Monitored Cap.
- Interaction features:
	- `Total_Maintenance` = Planned + Forced + Other Reasons
	- `Available_Capacity` = Monitored Cap. - Total Cap. Under Maintenace
	- `Capacity_Gap` = Programme - Actual
- Categorical encoding: label encoders for categorical columns (for example, `Power Station`).
- Station-level enrichment: merge with `station_features` and fill missing station stats with column means.

## Quick start

1) Create a virtual environment (optional but recommended).
2) Install dependencies.
3) Run the server.

```bash
pip install flask pandas numpy scikit-learn lightgbm xgboost
python app.py
```

Open http://localhost:5000 in your browser.

## Required model files

The app expects the following files to exist:

- `models/best_model_ensemble.pkl`
- `models/label_encoders.pkl`
- `models/station_features.pkl`

If they are missing, the server will start but predictions will fail. Place these files in a `models/` folder at the project root.

## Input data format

Upload a CSV with at least these columns:

- `Date`
- `Power Station`
- `Monitored Cap.(MW)`
- `Total Cap. Under Maintenace (MW)`
- `Planned Maintanence (MW)`
- `Forced Maintanence(MW)`
- `Other Reasons (MW)`
- `Programme (MW)`
- `Actual (MW)`

Additional columns are allowed; they will be ignored unless used by the model or encoders.

## API endpoints

- `GET /`: Dashboard UI
- `POST /api/predict`: Upload CSV and return predictions
- `GET /api/model-info`: Model metrics
- `GET /api/health`: Health check

## Notes

- Upload size limit is 16 MB.
- Only the first 50 predictions are shown in the UI table (all are still computed).

## Troubleshooting

- If you see model load errors, confirm the `models/` files exist and are readable.
- If `xgboost` or `lightgbm` fail to install on Windows, install the build tools for C++ or use prebuilt wheels.


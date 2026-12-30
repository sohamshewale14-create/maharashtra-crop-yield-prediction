# maharashtra-crop-yield-prediction

Streamlit app for Maharashtra crop yield prediction using a trained scikit-learn regression pipeline.

## Maharashtra Crop Yield Prediction

A Streamlit application that estimates crop yield in quintals per hectare from district, crop, season, soil, weather, and farm-input values. It uses the supplied Maharashtra CSV and a saved scikit-learn pipeline; the model is loaded at startup and is not retrained on each app run.

## Features

- Dataset-driven District, Crop, Season, and Soil Type dropdowns.
- Numeric inputs bounded by the values present in the dataset.
- A saved preprocessing and regression pipeline for the nine input features.
- Prediction display in क्विंटल/हेक्टर, with a two-decimal result.
- Marathi interface, agricultural styling, and an estimate disclaimer.

## Dataset and model

The target column is `Yield_Quintal_per_Hectare`. The 1,000-row dataset has no missing values or duplicate rows. Training uses median/mode imputation and one-hot encoding inside the model pipeline to avoid preprocessing leakage.

The selected model was a `RandomForestRegressor`, chosen by comparing regression pipelines on a held-out 20% test split (`random_state=42`):

| Model | R² | MAE | RMSE |
| --- | ---: | ---: | ---: |
| Random Forest | 0.9282 | 13.48 | 21.21 |
| Extra Trees | 0.9221 | 14.04 | 22.08 |
| HistGradientBoosting | 0.9152 | 15.33 | 23.05 |

These are results on the provided dataset's holdout split, not a guarantee of real-world accuracy. Actual yield can vary with conditions not represented in the data.

## Technologies

Python, Streamlit, pandas, NumPy, scikit-learn, and joblib.

## Setup and run

From the project directory:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

The app loads `crop_yield_maharashtra.csv` and `crop_yield_model.pkl` from the same directory as `app.py`.

## Project files

- `app.py` — Streamlit frontend and input validation.
- `crop_yield_maharashtra.csv` — supplied dataset.
- `crop_yield_model.pkl` — trained preprocessing and regression pipeline.
- `requirements.txt` — Python dependencies.

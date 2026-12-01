# Weather Forecasting Using LSTM

## Project Overview
This project develops and evaluates deep learning models for short-term weather forecasting using historical time-series data.

## Forecasting Objective
- Historical input window: 24 hours
- Sampling frequency: 10 minutes
- Forecast horizon: 1 hour
- Target variable: Temperature (T)
- Input features: Pressure, temperature, relative humidity, wind velocity and rainfall

## Methodology
1. Data preprocessing and cleaning
2. Exploratory data analysis
3. Chronological train, validation and test splitting
4. Feature scaling using training data
5. Time-series sequence generation
6. LSTM model training and evaluation
7. Comparison with a persistence baseline
8. Residual model experimentation and error analysis

## Model Results

| Model | MAE (°C) | RMSE (°C) |
|---|---:|---:|
| Persistence Baseline | 0.3184 | 0.5106 |
| Multivariate LSTM | 0.4772 | 0.6179 |
| Univariate LSTM | 0.3574 | 0.4811 |
| Compact LSTM | 0.4141 | 0.5966 |
| Residual LSTM | 0.2680 | 0.4120 |

The residual LSTM achieved the lowest reported MAE and RMSE among these experiments.

## Important Limitation
The same test period was used for multiple model comparisons. A fresh, untouched holdout period is recommended for stronger independent evaluation.

## Project Structure
- data/: Dataset files
- models/: Trained models and scalers
- reports/: Evaluation results, plots and educational report
- src/: Preprocessing, training and evaluation scripts
- requirements.txt: Python dependencies

## Installation

Install dependencies:

pip install -r requirements.txt

## Dataset
Kaggle: alistairking/weather-long-term-time-series-forecasting

## Documentation
Refer to reports/Weather_Forecasting_LSTM_Educational_Report.pdf for the detailed project explanation, methodology, experiments and interview preparation.

## Author
Aditya Dwivedi

# COVID-19 Data Analysis: End-to-End Pipeline

## Data source — important

This project **simulates** daily COVID-19 case/death/test data for 5
countries using an SIR (Susceptible-Infected-Recovered) epidemic model
with realistic noise and weekend under-reporting effects. It was built
this way because the environment that generated this had no internet
access to fetch the live Our World in Data (OWID) dataset.

**To use real data:** once you have internet access, swap the call in
`main()`:

```python
df = pd.read_csv(
    "https://raw.githubusercontent.com/owid/covid-19-data/master/"
    "public/data/owid-covid-data.csv"
)
df = df.rename(columns={"location": "country"})
df["date"] = pd.to_datetime(df["date"])
```

Then keep the rest of the pipeline (`clean_data`, `visualize_data`,
`engineer_features`, `train_and_evaluate`) — it already expects columns
named `date`, `country`, `population`, `new_cases`, `new_deaths`,
`new_tests`, which match OWID's real schema.

## Setup

```bash
pip install -r requirements.txt
```

## Run

```bash
python covid_pipeline.py
```

Charts are written to `outputs/`; metrics print to the console.

## What's covered

| Topic | Where |
|---|---|
| Data loading/generation | `generate_covid_data()`, `simulate_country()` |
| Data cleaning & manipulation (NumPy/Pandas) | `clean_data()` |
| Visualization (Matplotlib/Seaborn/Plotly) | `visualize_data()` |
| Feature engineering (rolling averages, CFR, positivity rate, growth rate) | `engineer_features()` |
| Train/test split | `train_and_evaluate()` |
| Feature scaling (StandardScaler) | `train_and_evaluate()` |
| Model training (Random Forest, class-balanced) | `train_and_evaluate()` |
| Model evaluation (accuracy, precision, recall, F1, ROC AUC, confusion matrix, feature importance) | `train_and_evaluate()` |

## Task defined

The model predicts **"surge days"** — days where the 7-day rolling
average of new cases is growing more than 5% day-over-day — using
recent case/death/test trends and calendar features.

## Results (Random Forest, test set)

- Accuracy: ~0.71
- Precision: ~0.49
- Recall: ~0.75
- F1 Score: ~0.59
- ROC AUC: ~0.80

(Recall was prioritized via `class_weight="balanced"` — for a public
health use case, missing a real surge is costlier than a false alarm.)

## Outputs

- `outputs/matplotlib_cases_pakistan.png`
- `outputs/seaborn_total_cases_by_country.png`
- `outputs/seaborn_correlation_heatmap.png`
- `outputs/plotly_cases_by_country.html` (interactive; requires `plotly`)
- `outputs/confusion_matrix.png`
- `outputs/roc_curve.png`
- `outputs/feature_importance.png`

## Uploading to GitHub

```bash
git init
git add .
git commit -m "COVID-19 analysis: end-to-end pipeline"
git branch -M main
git remote add origin <your-repo-url>
git push -u origin main
```

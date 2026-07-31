"""
COVID-19 Pandemic Data Analysis — End-to-End Pipeline
=======================================================
Data source note
-----------------
This script SIMULATES realistic COVID-19 daily case/death/test data for
several countries using an SIR (Susceptible-Infected-Recovered) epidemic
model with real-world-style noise, reporting lags, and weekend
under-reporting effects. It was built this way because the sandbox this
was generated in has no general internet access to download the live
Our World in Data (OWID) dataset.

To use REAL data instead, once you have internet access, replace the
`generate_covid_data()` call in main() with:

    df = pd.read_csv(
        "https://raw.githubusercontent.com/owid/covid-19-data/master/"
        "public/data/owid-covid-data.csv"
    )

...then adjust column names in clean_data()/engineer_features() to match
OWID's schema (new_cases, new_deaths, new_tests, location, date, etc.),
which is very close to what's used below.

Covers: Data loading/generation, cleaning & manipulation (NumPy/Pandas),
visualization (Matplotlib/Seaborn/Plotly), feature engineering,
train/test split, feature scaling, model training & evaluation
(scikit-learn).
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
try:
    import plotly.express as px
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, roc_auc_score
)

OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)
sns.set_theme(style="whitegrid")
np.random.seed(42)


# ---------------------------------------------------------------------------
# 1. DATA GENERATION (stand-in for real-world loading — see note above)
# ---------------------------------------------------------------------------
def simulate_country(country: str, population: int, days: int,
                      r0: float, outbreak_day: int) -> pd.DataFrame:
    """Simulate one country's daily COVID trajectory with a simple SIR model."""
    S, I, R = population - 10, 10, 0
    beta = r0 / 14.0     # transmission rate (infectious period ~14 days)
    gamma = 1.0 / 14.0   # recovery rate

    dates = pd.date_range("2020-03-01", periods=days, freq="D")
    rows = []
    for t, date in enumerate(dates):
        if t < outbreak_day:
            new_cases, new_deaths, new_tests = 0, 0, np.random.poisson(500)
        else:
            new_infections = beta * S * I / population
            new_recoveries = gamma * I
            S -= new_infections
            I += new_infections - new_recoveries
            R += new_recoveries
            S, I, R = max(S, 0), max(I, 0), max(R, 0)

            noise = np.random.normal(1.0, 0.15)
            new_cases = max(0, new_infections * noise)
            new_deaths = max(0, new_cases * np.random.uniform(0.01, 0.025))
            new_tests = max(new_cases, np.random.poisson(new_cases * 8 + 300))

            # Weekend under-reporting effect (common in real reporting data)
            if date.dayofweek >= 5:
                new_cases *= 0.6
                new_deaths *= 0.6
                new_tests *= 0.5

        rows.append({
            "date": date,
            "country": country,
            "population": population,
            "new_cases": round(new_cases),
            "new_deaths": round(new_deaths),
            "new_tests": round(new_tests),
        })
    return pd.DataFrame(rows)


def generate_covid_data() -> pd.DataFrame:
    """Build a multi-country simulated COVID dataset."""
    countries = [
        ("Pakistan",  220_000_000, 2.4, 20),
        ("USA",       331_000_000, 2.8, 10),
        ("India",    1_380_000_000, 2.2, 25),
        ("Germany",    83_000_000, 2.6, 15),
        ("Brazil",     212_000_000, 2.5, 18),
    ]
    frames = [simulate_country(c, pop, days=500, r0=r0, outbreak_day=od)
              for c, pop, r0, od in countries]
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# 2. DATA CLEANING & MANIPULATION (NumPy / Pandas)
# ---------------------------------------------------------------------------
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    print("\n--- Cleaning ---")
    print("Shape before cleaning:", df.shape)
    print("Missing values:\n", df.isnull().sum())
    print("Duplicate rows:", df.duplicated().sum())

    df = df.drop_duplicates()
    df = df.dropna()

    # Real COVID reporting data frequently has negative "new_cases" values
    # (due to retroactive corrections) — clip these to zero.
    for col in ["new_cases", "new_deaths", "new_tests"]:
        df[col] = np.clip(df[col], 0, None)

    df = df.sort_values(["country", "date"]).reset_index(drop=True)
    print("Shape after cleaning:", df.shape)
    return df


# ---------------------------------------------------------------------------
# 3. VISUALIZATION (Matplotlib, Seaborn, Plotly)
# ---------------------------------------------------------------------------
def visualize_data(df: pd.DataFrame) -> None:
    print("\n--- Visualizing ---")

    # Matplotlib: case trajectory for one country
    pak = df[df["country"] == "Pakistan"]
    plt.figure(figsize=(9, 5))
    plt.plot(pak["date"], pak["new_cases"], color="steelblue", linewidth=1)
    plt.title("Daily New COVID-19 Cases — Pakistan (simulated)")
    plt.xlabel("Date")
    plt.ylabel("New cases")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/matplotlib_cases_pakistan.png", dpi=150)
    plt.close()

    # Seaborn: total cases by country (bar)
    totals = df.groupby("country")["new_cases"].sum().sort_values(ascending=False)
    plt.figure(figsize=(7, 5))
    sns.barplot(x=totals.values, y=totals.index, hue=totals.index,
                palette="viridis", legend=False)
    plt.title("Total Simulated Cases by Country")
    plt.xlabel("Total cases")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/seaborn_total_cases_by_country.png", dpi=150)
    plt.close()

    # Seaborn: correlation heatmap
    numeric_cols = ["new_cases", "new_deaths", "new_tests", "population"]
    plt.figure(figsize=(6, 5))
    sns.heatmap(df[numeric_cols].corr(), annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/seaborn_correlation_heatmap.png", dpi=150)
    plt.close()

    # Plotly: interactive multi-country time series
    if PLOTLY_AVAILABLE:
        fig = px.line(
            df, x="date", y="new_cases", color="country",
            title="Daily New Cases by Country (simulated, interactive)"
        )
        fig.write_html(f"{OUT_DIR}/plotly_cases_by_country.html")
    else:
        print("plotly not installed — skipping interactive chart "
              "(run 'pip install plotly' to enable it).")

    print(f"Saved charts to '{OUT_DIR}/'")


# ---------------------------------------------------------------------------
# 4. FEATURE ENGINEERING
# ---------------------------------------------------------------------------
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    print("\n--- Feature Engineering ---")

    df = df.sort_values(["country", "date"]).reset_index(drop=True)

    # 7-day rolling averages (standard epidemiological smoothing)
    for col in ["new_cases", "new_deaths", "new_tests"]:
        df[f"{col}_7d_avg"] = (
            df.groupby("country")[col]
              .transform(lambda s: s.rolling(7, min_periods=1).mean())
        )

    # Case fatality rate proxy and positivity rate
    df["case_fatality_rate"] = df["new_deaths_7d_avg"] / df["new_cases_7d_avg"].replace(0, np.nan)
    df["case_fatality_rate"] = df["case_fatality_rate"].fillna(0)
    df["test_positivity_rate"] = (df["new_cases_7d_avg"] / df["new_tests_7d_avg"].replace(0, np.nan)).fillna(0)

    # Cases per million (population-normalized — standard epi metric)
    df["cases_per_million"] = df["new_cases"] / df["population"] * 1_000_000

    # Day-over-day growth rate of the 7-day average
    df["growth_rate"] = (
        df.groupby("country")["new_cases_7d_avg"]
          .pct_change().replace([np.inf, -np.inf], 0).fillna(0)
    )

    # Calendar features
    df["day_of_week"] = df["date"].dt.dayofweek
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    # Target: "surge day" — is the 7-day average growing faster than 5%?
    df["surge_day"] = (df["growth_rate"] > 0.05).astype(int)

    print("New columns added:", [
        "new_cases_7d_avg", "new_deaths_7d_avg", "new_tests_7d_avg",
        "case_fatality_rate", "test_positivity_rate", "cases_per_million",
        "growth_rate", "day_of_week", "is_weekend", "surge_day (target)"
    ])
    return df


# ---------------------------------------------------------------------------
# 5. TRAIN/TEST SPLIT, SCALING, MODEL TRAINING, EVALUATION
# ---------------------------------------------------------------------------
def train_and_evaluate(df: pd.DataFrame) -> None:
    print("\n--- Train/Test Split ---")
    feature_cols = [
        "new_cases_7d_avg", "new_deaths_7d_avg", "new_tests_7d_avg",
        "case_fatality_rate", "test_positivity_rate", "cases_per_million",
        "is_weekend", "day_of_week"
    ]
    X = df[feature_cols]
    y = df["surge_day"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")
    print("Target balance (train):\n", y_train.value_counts(normalize=True))

    print("\n--- Feature Scaling ---")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("\n--- Model Training (Random Forest Classifier) ---")
    model = RandomForestClassifier(
        n_estimators=300, max_depth=8, class_weight="balanced", random_state=42
    )
    model.fit(X_train_scaled, y_train)

    print("\n--- Model Evaluation ---")
    y_pred = model.predict(X_test_scaled)
    y_proba = model.predict_proba(X_test_scaled)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    auc = roc_auc_score(y_test, y_proba)

    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1 Score : {f1:.4f}")
    print(f"ROC AUC  : {auc:.4f}")
    print("\nClassification Report:\n", classification_report(y_test, y_pred, zero_division=0))

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["no surge", "surge"],
                yticklabels=["no surge", "surge"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix — Surge Day Prediction")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/confusion_matrix.png", dpi=150)
    plt.close()

    # ROC curve
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"ROC curve (AUC = {auc:.2f})", color="darkorange")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve — Surge Day Prediction")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/roc_curve.png", dpi=150)
    plt.close()

    # Feature importance
    importances = pd.Series(model.feature_importances_, index=feature_cols).sort_values()
    plt.figure(figsize=(7, 5))
    importances.plot(kind="barh", color="teal")
    plt.title("Feature Importance — Random Forest")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/feature_importance.png", dpi=150)
    plt.close()

    print(f"Saved evaluation charts to '{OUT_DIR}/'")


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main():
    df = generate_covid_data()
    df = clean_data(df)
    visualize_data(df)
    df = engineer_features(df)
    train_and_evaluate(df)
    print("\nPipeline complete.")


if __name__ == "__main__":
    main()

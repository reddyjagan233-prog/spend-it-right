"""EnCode 2027 'Spend It Right' — Day 1: clean data, baseline vs model.

Predicts engagement rate (ER %), NOT potential reach (reach is ~30% of
followers in this dataset, so predicting it is leakage).

Run:  pip install -r requirements.txt && python day1.py
Outputs: creators_clean.csv + a baseline-vs-model table printed to console.
"""
import io
import re
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, median_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_URL = ("https://www.kaggle.com/api/v1/datasets/download/"
            "bhavyadhingra00020/top-100-social-media-influencers-2024-countrywise")
HERE = Path(__file__).parent

NICHES = {
    "sports": r"cricket|football|sport|athlete|tennis|basketball|racing|wrestl|boxing",
    "fitness": r"fitness|gym|yoga|health|workout|nutrition",
    "beauty_fashion": r"beauty|fashion|makeup|style|skincare|model",
    "entertainment": r"actor|actress|film|music|singer|celebrity|dance|drama",
    "comedy": r"comedy|comedian|humou?r|meme|funny",
    "food": r"food|chef|cooking|recipe|restaurant",
    "tech_gaming": r"tech|gaming|gamer|software|esport|gadget",
    "travel": r"travel|tourism|adventure|photography",
    "education_business": r"education|business|entrepreneur|finance|marketing|motivation",
    "politics_news": r"politic|news|journalist|government",
    "family_lifestyle": r"family|lifestyle|parent|kids|home|diy|craft",
}


def parse_number(value):
    """'267.1M' -> 267100000, '0.87%' -> 0.87, '-' -> NaN."""
    if pd.isna(value):
        return np.nan
    text = str(value).strip().replace(",", "").replace("%", "")
    if text in ("", "-"):
        return np.nan
    mult = {"K": 1e3, "M": 1e6, "B": 1e9}
    if text[-1].upper() in mult:
        return float(text[:-1]) * mult[text[-1].upper()]
    return float(text)


def niche(topic):
    text = str(topic).lower()
    for name, pattern in NICHES.items():
        if re.search(pattern, text):
            return name
    return "other"


def load_creators():
    zip_path = HERE / "dataset.zip"
    if not zip_path.exists():
        print("Downloading dataset (Apache 2.0, no login needed)...")
        urllib.request.urlretrieve(DATA_URL, zip_path)
    frames = []
    with zipfile.ZipFile(zip_path) as archive:
        for name in archive.namelist():
            if not name.endswith(".csv") or "all-countries" in name:
                continue  # all-countries duplicates the per-country rows
            platform = Path(name).name.split("_")[0]
            frame = pd.read_csv(io.BytesIO(archive.read(name)))
            frame["platform"] = platform
            frames.append(frame)
    df = pd.concat(frames, ignore_index=True)
    df = df.rename(columns={
        "NAME": "name", "COUNTRY": "country",
        "TOPIC OF INFLUENCE": "topic",
    })
    df["followers"] = df["FOLLOWERS"].map(parse_number)
    df["er"] = df["ER"].map(parse_number)  # engagement rate, in %
    df = df.drop_duplicates(subset=["name", "platform", "country"])
    df = df[(df["followers"] >= 50_000) & (df["er"] > 0) & (df["er"] <= 10)]
    df["niche"] = df["topic"].map(niche)
    df["log_followers"] = np.log10(df["followers"])
    # Labelled cost ESTIMATE only — the dataset has no real prices.
    df["est_cost_inr"] = (df["followers"] / 1000 * 200 * (df["er"] / 2)).round()
    cols = ["name", "platform", "country", "topic", "niche",
            "followers", "log_followers", "er", "est_cost_inr"]
    return df[cols].reset_index(drop=True)


def evaluate(name, y_true, y_pred):
    return {
        "model": name,
        "MAE (ER pts)": round(mean_absolute_error(y_true, y_pred), 3),
        "Median AE": round(median_absolute_error(y_true, y_pred), 3),
    }


def main():
    df = load_creators()
    print(f"Clean creators: {len(df):,}  |  platforms: "
          f"{df['platform'].value_counts().to_dict()}")
    df.to_csv(HERE / "creators_clean.csv", index=False)

    features = ["log_followers", "platform", "niche", "country"]
    train, test = train_test_split(df, test_size=0.2, random_state=42)

    results = []
    # Dumb baseline every model must beat: predict the median ER for all.
    results.append(evaluate(
        "Baseline (median ER)", test["er"],
        np.full(len(test), train["er"].median())))

    prep = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), ["log_followers"]),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]),
         ["platform", "niche", "country"]),
    ])
    for label, model in [
        ("Ridge", Ridge()),
        ("HistGradientBoosting", HistGradientBoostingRegressor(
            random_state=42)),
    ]:
        pipe = Pipeline([("prep", prep), ("model", model)])
        pipe.fit(train[features], np.log1p(train["er"]))  # ER is skewed
        pred = np.expm1(pipe.predict(test[features])).clip(min=0)
        results.append(evaluate(label, test["er"], pred))

    print("\nHeld-out results (lower is better):")
    print(pd.DataFrame(results).to_string(index=False))
    print("\nSaved creators_clean.csv — Day 1 done. "
          "Next: budget optimizer + Streamlit UI.")


if __name__ == "__main__":
    main()

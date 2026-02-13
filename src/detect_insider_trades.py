import pandas as pd
import joblib
import numpy as np

from config import STOCK_DATA_PATH, NEWS_DATA_PATH, MODEL_PATH, SUSPICIOUS_OUTPUT_PATH
from feature_engineering import feature_engineering


def detect_insider_trades():
    print("📌 Loading trained model...")
    model = joblib.load(MODEL_PATH)

    stock_df = pd.read_csv(STOCK_DATA_PATH)
    news_df = pd.read_csv(NEWS_DATA_PATH)

    print("📌 Feature engineering...")
    df = feature_engineering(stock_df, news_df)

    X = df[[
        "moving_avg_7",
        "moving_avg_14",
        "rsi",
        "price_change_pct",
        "volume_change_pct",
        "sentiment_score"
    ]]

    print("📌 Predicting suspicious trades...")
    df["prediction"] = model.predict(X)

    # SAFE probability scoring
    proba = model.predict_proba(X)

    if proba.shape[1] == 2:
        df["risk_score"] = proba[:, 1] * 100
    else:
        # Model trained on only one class (only 0 or only 1)
        df["risk_score"] = 0

    suspicious_df = df[df["prediction"] == 1].copy()

    if len(suspicious_df) == 0:
        print("⚠️ No suspicious trades detected.")
    else:
        suspicious_df.sort_values(by="risk_score", ascending=False, inplace=True)

    suspicious_df.to_csv(SUSPICIOUS_OUTPUT_PATH, index=False)

    print(f"🚨 Total suspicious trades found: {len(suspicious_df)}")
    print("✅ Suspicious trades saved at:", SUSPICIOUS_OUTPUT_PATH)


if __name__ == "__main__":
    detect_insider_trades()

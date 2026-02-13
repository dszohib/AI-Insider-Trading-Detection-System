import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.ensemble import RandomForestClassifier

from config import STOCK_DATA_PATH, NEWS_DATA_PATH, MODEL_PATH, REPORT_PATH
from feature_engineering import feature_engineering


def train_model():
    print("📌 Loading stock + news datasets...")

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

    y = df["suspicious"]

    print("📌 Splitting dataset...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("📌 Training ML model...")
    model = RandomForestClassifier(n_estimators=250, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)

    print("✅ Accuracy:", acc)
    print(report)

    joblib.dump(model, MODEL_PATH)

    with open(REPORT_PATH, "w") as f:
        f.write("AI INSIDER TRADING DETECTION REPORT\n")
        f.write("===================================\n\n")
        f.write(f"Accuracy: {acc}\n\n")
        f.write(report)

    print("✅ Model saved:", MODEL_PATH)
    print("📌 Report saved:", REPORT_PATH)


if __name__ == "__main__":
    train_model()

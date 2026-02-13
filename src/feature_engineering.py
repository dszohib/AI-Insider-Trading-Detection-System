import pandas as pd
import numpy as np


def calculate_rsi(series, period=14):
    delta = series.diff()

    gain = delta.where(delta > 0, 0).rolling(period).mean()
    loss = -delta.where(delta < 0, 0).rolling(period).mean()

    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))

    return rsi


def feature_engineering(stock_df: pd.DataFrame, news_df: pd.DataFrame):
    # Ensure numeric conversion
    stock_df["close"] = pd.to_numeric(stock_df["close"], errors="coerce")
    stock_df["volume"] = pd.to_numeric(stock_df["volume"], errors="coerce")

    stock_df.dropna(subset=["close", "volume"], inplace=True)

    stock_df["moving_avg_7"] = stock_df["close"].rolling(7).mean()
    stock_df["moving_avg_14"] = stock_df["close"].rolling(14).mean()

    stock_df["rsi"] = calculate_rsi(stock_df["close"])

    stock_df["price_change_pct"] = stock_df["close"].pct_change() * 100
    stock_df["volume_change_pct"] = stock_df["volume"].pct_change() * 100

    stock_df["volume_spike"] = (stock_df["volume_change_pct"] > 50).astype(int)
    stock_df["price_spike"] = (stock_df["price_change_pct"].abs() > 5).astype(int)

    stock_df.fillna(0, inplace=True)

    stock_df["sentiment_score"] = np.random.choice(
        news_df["sentiment_score"], size=len(stock_df)
    )

    stock_df["suspicious"] = (
        (stock_df["volume_spike"] == 1) & (stock_df["price_spike"] == 1)
    ).astype(int)

    return stock_df

import yfinance as yf
import pandas as pd
from config import STOCK_DATA_PATH


def fetch_stock_data(ticker="AAPL", period="6mo"):
    print(f"📌 Downloading stock data for {ticker}...")

    df = yf.download(ticker, period=period, auto_adjust=False)

    # Fix multi-index columns issue
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df.reset_index(inplace=True)

    df.rename(columns={
        "Date": "date",
        "Open": "open",
        "High": "high",
        "Low": "low",
        "Close": "close",
        "Volume": "volume"
    }, inplace=True)

    # Ensure numeric columns
    df["open"] = pd.to_numeric(df["open"], errors="coerce")
    df["high"] = pd.to_numeric(df["high"], errors="coerce")
    df["low"] = pd.to_numeric(df["low"], errors="coerce")
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce")

    df.dropna(inplace=True)

    df.to_csv(STOCK_DATA_PATH, index=False)

    print("✅ Stock data saved at:", STOCK_DATA_PATH)
    return df


if __name__ == "__main__":
    fetch_stock_data()

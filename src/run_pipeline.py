from fetch_stock_data import fetch_stock_data
from generate_news_data import generate_news_data
from train_model import train_model
from detect_insider_trades import detect_insider_trades


def run_pipeline():
    print("🚀 Running AI Insider Trading Detection System...\n")

    fetch_stock_data(ticker="AAPL", period="6mo")
    generate_news_data()
    train_model()
    detect_insider_trades()

    print("\n✅ Pipeline Completed Successfully!")


if __name__ == "__main__":
    run_pipeline()

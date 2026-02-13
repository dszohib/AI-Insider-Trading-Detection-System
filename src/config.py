import os

STOCK_DATA_PATH = "data/stock_data.csv"
NEWS_DATA_PATH = "data/news_data.csv"

MODEL_PATH = "models/insider_detector.pkl"

SUSPICIOUS_OUTPUT_PATH = "outputs/suspicious_trades.csv"
REPORT_PATH = "outputs/evaluation_report.txt"

os.makedirs("data", exist_ok=True)
os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

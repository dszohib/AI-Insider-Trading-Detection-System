# 📈 AI Insider Trading Detection System

This project detects suspicious stock trading activity using:
- Stock market price movement
- Volume spikes
- Technical indicators (RSI, Moving Averages)
- News sentiment scoring (simulated)
- Machine Learning classification

---

## 🚀 Features
✅ Downloads real stock market data automatically using yfinance  
✅ Generates simulated finance news sentiment dataset  
✅ Creates RSI + Moving Averages  
✅ Detects unusual volume + price spikes  
✅ Trains RandomForest ML model  
✅ Predicts suspicious insider trading activity  
✅ Saves suspicious alerts to CSV file  

---

## 📂 Folder Structure

AI-Insider-Trading-Detection-System/
│
├── data/
│   ├── stock_data.csv
│   ├── news_data.csv
│
├── models/
│   ├── insider_detector.pkl
│
├── outputs/
│   ├── suspicious_trades.csv
│   ├── evaluation_report.txt
│
├── src/
│   ├── config.py
│   ├── fetch_stock_data.py
│   ├── generate_news_data.py
│   ├── feature_engineering.py
│   ├── train_model.py
│   ├── detect_insider_trades.py
│   ├── run_pipeline.py
│
├── requirements.txt
└── README.md

---

## ⚙️ Installation

```bash
pip install -r requirements.txt
# AI-Insider-Trading-Detection-System

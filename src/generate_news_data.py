import pandas as pd
import random
from config import NEWS_DATA_PATH


def generate_news_data():
    print("📌 Generating simulated finance news headlines...")

    headlines = [
        "Company announces major acquisition deal",
        "CEO resigns unexpectedly",
        "Quarterly earnings beat expectations",
        "Government launches investigation",
        "New product launch boosts investor confidence",
        "Stock downgraded by major bank",
        "Rumors of insider trading spread online",
        "Company faces lawsuit over fraud allegations",
        "Major partnership announced",
        "Unexpected rise in revenue reported"
    ]

    sentiments = [-1, -0.5, 0, 0.5, 1]

    rows = []
    for i in range(200):
        rows.append({
            "news_id": i,
            "headline": random.choice(headlines),
            "sentiment_score": random.choice(sentiments)
        })

    df = pd.DataFrame(rows)
    df.to_csv(NEWS_DATA_PATH, index=False)

    print("✅ News data saved at:", NEWS_DATA_PATH)
    return df


if __name__ == "__main__":
    generate_news_data()

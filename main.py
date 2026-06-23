#!/usr/bin/env python3
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier


def load_data(path: str) -> pd.DataFrame:
    # Load transaction data from a CSV file.
    return pd.read_csv(path)


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    # TODO: implement real feature engineering
    return df.fillna(0)


def train_model(X, y) -> RandomForestClassifier:
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)
    return model


def main():
    # Example usage with placeholder data
    data = load_data('data/transactions.csv')
    df = preprocess(data)
    X = df.drop('label', axis=1)
    y = df['label']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = train_model(X_train, y_train)
    print(f"Model trained on {len(X_train)} samples. Ready for fraud detection.")


if __name__ == '__main__':
    main()

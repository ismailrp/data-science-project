"""Load the trained model and run predictions."""
import pickle

import pandas as pd


def load_model(model_path: str = "models/saved_models/iris_model.pkl"):
    with open(model_path, "rb") as f:
        return pickle.load(f)


def predict(model, X: pd.DataFrame):
    return model.predict(X)


if __name__ == "__main__":
    model = load_model()
    df = pd.read_csv("data/processed/iris_processed.csv")
    features = [
        "sepal length (cm)", "sepal width (cm)",
        "petal length (cm)", "petal width (cm)",
        "petal_area", "sepal_area",
    ]
    preds = predict(model, df[features].head())
    print("Predictions:", preds)

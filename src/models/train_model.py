"""Train a classifier on the processed Iris dataset and save it."""
import pickle
from pathlib import Path

import polars as pl
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from src.features.build_features import FEATURE_COLUMNS


def load_config(config_path: str = "config/config.yaml") -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def train_model(config: dict | None = None):
    config = config or load_config()

    df = pl.read_csv(config["data"]["processed_path"])
    features = FEATURE_COLUMNS + ["petal_area", "sepal_area"]
    X = df.select(features).to_numpy()
    y = df.select("target").to_numpy().ravel()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=config["data"]["test_size"],
        random_state=config["data"]["random_state"],
    )

    model = RandomForestClassifier(
        n_estimators=config["model"]["n_estimators"],
        max_depth=config["model"]["max_depth"],
        random_state=config["model"]["random_state"],
    )
    model.fit(X_train, y_train)

    save_path = Path(config["model"]["save_path"])
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "wb") as f:
        pickle.dump(model, f)

    return model, X_test, y_test


if __name__ == "__main__":
    model, X_test, y_test = train_model()
    print(f"Model trained and saved. Test accuracy: {model.score(X_test, y_test):.4f}")

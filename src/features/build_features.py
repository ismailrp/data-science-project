"""Feature engineering for the Iris dataset."""
import pandas as pd
from pathlib import Path


FEATURE_COLUMNS = [
    "sepal length (cm)",
    "sepal width (cm)",
    "petal length (cm)",
    "petal width (cm)",
]


def build_features(input_path: str = "data/raw/iris.csv",
                    output_path: str = "data/processed/iris_processed.csv") -> pd.DataFrame:
    df = pd.read_csv(input_path)

    df["petal_area"] = df["petal length (cm)"] * df["petal width (cm)"]
    df["sepal_area"] = df["sepal length (cm)"] * df["sepal width (cm)"]

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


if __name__ == "__main__":
    df = build_features()
    print(f"Saved processed dataset with {df.shape[1]} columns to data/processed/iris_processed.csv")

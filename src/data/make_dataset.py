"""Load the Iris dataset and save it as raw CSV."""
import pandas as pd
from pathlib import Path
from sklearn.datasets import load_iris


def make_dataset(output_path: str = "data/raw/iris.csv") -> pd.DataFrame:
    iris = load_iris(as_frame=True)
    df = iris.frame
    df["species"] = df["target"].map(dict(enumerate(iris.target_names)))

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


if __name__ == "__main__":
    df = make_dataset()
    print(f"Saved {len(df)} rows to data/raw/iris.csv")

"""Feature engineering for the Iris dataset."""
import polars as pl
from pathlib import Path


FEATURE_COLUMNS = [
    "sepal length (cm)",
    "sepal width (cm)",
    "petal length (cm)",
    "petal width (cm)",
]


def build_features(input_path: str = "data/raw/iris.csv",
                    output_path: str = "data/processed/iris_processed.csv") -> pl.DataFrame:
    df = pl.read_csv(input_path)

    df = df.with_columns(
        (pl.col("petal length (cm)") * pl.col("petal width (cm)")).alias("petal_area"),
        (pl.col("sepal length (cm)") * pl.col("sepal width (cm)")).alias("sepal_area"),
    )

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.write_csv(output_path)
    return df


if __name__ == "__main__":
    df = build_features()
    print(f"Saved processed dataset with {df.width} columns to data/processed/iris_processed.csv")

"""Load the Iris dataset and save it as raw CSV."""
import polars as pl
from pathlib import Path
from sklearn.datasets import load_iris


def make_dataset(output_path: str = "data/raw/iris.csv") -> pl.DataFrame:
    iris = load_iris(as_frame=True)
    df = pl.from_pandas(iris.frame)
    species_map = dict(enumerate(iris.target_names))
    df = df.with_columns(
        pl.col("target").replace_strict(species_map).alias("species")
    )

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.write_csv(output_path)
    return df


if __name__ == "__main__":
    df = make_dataset()
    print(f"Saved {len(df)} rows to data/raw/iris.csv")

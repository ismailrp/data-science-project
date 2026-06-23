import pandas as pd

from src.data.make_dataset import make_dataset
from src.features.build_features import build_features, FEATURE_COLUMNS


def test_make_dataset_shape(tmp_path):
    output_path = tmp_path / "iris.csv"
    df = make_dataset(output_path=str(output_path))

    assert output_path.exists()
    assert df.shape[0] == 150
    for col in FEATURE_COLUMNS:
        assert col in df.columns


def test_build_features_adds_columns(tmp_path):
    raw_path = tmp_path / "iris.csv"
    processed_path = tmp_path / "iris_processed.csv"
    make_dataset(output_path=str(raw_path))

    df = build_features(input_path=str(raw_path), output_path=str(processed_path))

    assert "petal_area" in df.columns
    assert "sepal_area" in df.columns
    assert processed_path.exists()

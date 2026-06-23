from src.data.make_dataset import make_dataset
from src.features.build_features import build_features
from src.models.train_model import train_model, load_config


def test_train_model_accuracy(tmp_path):
    raw_path = tmp_path / "iris.csv"
    processed_path = tmp_path / "iris_processed.csv"
    model_path = tmp_path / "iris_model.pkl"

    make_dataset(output_path=str(raw_path))
    build_features(input_path=str(raw_path), output_path=str(processed_path))

    config = load_config()
    config["data"]["processed_path"] = str(processed_path)
    config["model"]["save_path"] = str(model_path)

    model, X_test, y_test = train_model(config=config)

    assert model_path.exists()
    assert model.score(X_test, y_test) > 0.8

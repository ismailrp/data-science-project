"""Generate exploratory and evaluation plots for the Iris dataset."""
from pathlib import Path

import matplotlib.pyplot as plt
import polars as pl
import seaborn as sns


def plot_pairplot(input_path: str = "data/raw/iris.csv",
                   output_dir: str = "reports/figures/"):
    df = pl.read_csv(input_path)
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    sns.pairplot(df.to_pandas(), hue="species")
    plt.savefig(f"{output_dir}/pairplot.png")
    plt.close()


def plot_feature_importance(model, feature_names, output_dir: str = "reports/figures/"):
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    order = sorted(range(len(feature_names)), key=lambda i: model.feature_importances_[i])
    names = [feature_names[i] for i in order]
    importances = [model.feature_importances_[i] for i in order]

    plt.barh(names, importances)
    plt.title("Feature Importance")
    plt.tight_layout()
    plt.savefig(f"{output_dir}/feature_importance.png")
    plt.close()


if __name__ == "__main__":
    plot_pairplot()
    print("Saved pairplot to reports/figures/pairplot.png")

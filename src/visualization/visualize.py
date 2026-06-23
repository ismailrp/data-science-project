"""Generate exploratory and evaluation plots for the Iris dataset."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def plot_pairplot(input_path: str = "data/raw/iris.csv",
                   output_dir: str = "reports/figures/"):
    df = pd.read_csv(input_path)
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    sns.pairplot(df, hue="species")
    plt.savefig(f"{output_dir}/pairplot.png")
    plt.close()


def plot_feature_importance(model, feature_names, output_dir: str = "reports/figures/"):
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    importances = pd.Series(model.feature_importances_, index=feature_names).sort_values()
    importances.plot(kind="barh", title="Feature Importance")
    plt.tight_layout()
    plt.savefig(f"{output_dir}/feature_importance.png")
    plt.close()


if __name__ == "__main__":
    plot_pairplot()
    print("Saved pairplot to reports/figures/pairplot.png")

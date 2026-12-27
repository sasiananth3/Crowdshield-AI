"""Plot only saved measurements. SVG output keeps labels and scales inspectable."""

import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read(name):
    return json.loads(Path(f"reports/{name}.json").read_text())


def plot():
    plt.rcParams.update(
        {
            "svg.fonttype": "none",
            "svg.hashsalt": "crowdshield",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.prop_cycle": plt.cycler(
                color=["#24538c", "#02836c", "#b96017", "#8055ad"]
            ),
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    a, b, c, d = axes.flat
    for i, name in enumerate(("original", "phase4")):
        r = read("runtime_" + name)
        a.bar(
            np.arange(5) + i * 0.38,
            [v["mae"] for v in r["by_count"].values()],
            0.38,
            label=["Original", "Default"][i],
        )
    a.set_xticks(np.arange(5) + 0.19, ["0–49", "50–99", "100–149", "150–199", "200+"])
    a.set_title("ShanghaiTech B · MAE by true count")
    mall = read("forecast_v3_evaluation")["mall"]["horizons"]
    for key, label in [
        ("persistence", "Persistence"),
        ("linear_trend", "Linear"),
        ("univariate_lstm_raw", "Univariate LSTM"),
        ("multivariate_lstm_residual", "Residual LSTM"),
    ]:
        b.plot(
            list(mall),
            [v[key].get("ensemble", v[key])["mae"] for v in mall.values()],
            "o-",
            label=label,
        )
    b.set_title("Mall · archived MAE using manual input counts")
    b.set_xlabel("Horizon in frames")
    for item in read("pilot"):
        for ax, metric in [(c, "training_loss"), (d, "validation_mae")]:
            points = np.array(
                [[e[metric] for e in run["curve"]] for run in item["runs"]]
            )
            epochs = [e["epoch"] for e in item["runs"][0]["curve"]]
            ax.plot(epochs, points.mean(axis=0), "o-", label=item["name"])
            ax.set_xticks(epochs)
            ax.set_xlabel("Epoch · mean over three seeds")
    c.set_title("Part B pilot · training objective")
    d.set_title("Part B pilot · validation MAE")
    for ax in axes.flat:
        ax.legend(frameon=False, fontsize=9)
        ax.grid(axis="y", alpha=0.18)
    fig.savefig("reports/comparison.svg", metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    plot()

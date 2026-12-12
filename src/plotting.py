import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from config import CORR_THRESHOLD, TARGET


def save_correlation_plot(correlations, output_dir):
    # Display correlations in descending absolute strength for easier review.
    ordered = correlations.abs().sort_values(ascending=False).index
    fig, ax = plt.subplots(figsize=(8, 7))
    correlations.loc[ordered].plot(kind="barh", ax=ax)
    ax.invert_yaxis()
    ax.axvline(CORR_THRESHOLD, color="red", linestyle="--")
    ax.axvline(-CORR_THRESHOLD, color="red", linestyle="--")
    ax.set_title(f"Training-set correlation with {TARGET}")
    fig.tight_layout()
    fig.savefig(output_dir / "paper_fig_corr.png", dpi=200)
    plt.close(fig)


def save_comparison_plot(results, output_dir):
    ordered = results.sort_values("R2", ascending=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    bars = axes[0].barh(ordered["Model"], ordered["R2"], color="#4C72B0")
    axes[0].set_xlabel("R² (higher is better)")
    axes[0].set_title("All-feature model comparison")
    axes[0].set_xlim(min(0, ordered["R2"].min() - 0.3), 0.90)
    for bar in bars:
        value = bar.get_width()
        axes[0].text(
            value + (0.01 if value >= 0 else -0.01),
            bar.get_y() + bar.get_height() / 2,
            f"{value:.4f}",
            va="center",
            ha="left" if value >= 0 else "right",
            fontsize=9,
        )

    positions = np.arange(len(ordered))
    axes[1].barh(
        positions + 0.19, ordered["MAE"], height=0.38,
        label="MAE", color="#55A868"
    )
    axes[1].barh(
        positions - 0.19, ordered["RMSE"], height=0.38,
        label="RMSE", color="#DD8452"
    )
    axes[1].set_yticks(positions)
    axes[1].set_yticklabels(ordered["Model"])
    axes[1].set_xlabel("Error in Exam Score points (lower is better)")
    axes[1].set_title("All-feature errors")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(output_dir / "paper_fig_model_comparison.png", dpi=200)
    plt.close(fig)


def save_actual_vs_predicted(fixed_name, y_test, fixed_prediction,
                             tuned_prediction, output_dir):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, prediction, title in zip(
        axes,
        [fixed_prediction, tuned_prediction],
        [fixed_name, "Constrained tuned ensemble"],
    ):
        ax.scatter(y_test, prediction, alpha=0.3, s=10)
        limits = [
            min(y_test.min(), prediction.min()),
            max(y_test.max(), prediction.max()),
        ]
        ax.plot(limits, limits, color="red")
        ax.set_xlabel("Actual score")
        ax.set_ylabel("Predicted score")
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output_dir / "paper_fig_actual_vs_pred.png", dpi=200)
    plt.close(fig)


def save_importance_plots(experiment2_importance, permutation, output_dir):
    fig, ax = plt.subplots(figsize=(9, 8))
    sns.barplot(
        data=experiment2_importance,
        y="Feature",
        x="R2 drop",
        color="steelblue",
        ax=ax,
    )
    ax.set_title("Experiment 2: grouped permutation importance")
    ax.set_xlabel("Held-out R² drop after permuting original predictor")
    fig.tight_layout()
    fig.savefig(
        output_dir / "experiment2_fig_grouped_importance.png", dpi=200
    )
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.barplot(
        data=permutation, y="Feature", x="R2 drop",
        color="steelblue", ax=ax
    )
    ax.set_title("Permutation importance (test-set R² drop)")
    fig.tight_layout()
    fig.savefig(output_dir / "paper_fig_perm_importance.png", dpi=200)
    plt.close(fig)

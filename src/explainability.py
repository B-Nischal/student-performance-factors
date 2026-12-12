import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import SEED


def run_explanations(X_train, X_test, y_test, fitted_models, ensemble_names,
                     ensemble_weights, output_dir):
    # Load optional explainability dependencies separately so core analysis can run without them.
    try:
        import shap
        from lime.lime_tabular import LimeTabularExplainer
    except ImportError:
        print(
            "Skipping SHAP/LIME explanations; install the optional packages "
            "'shap' and 'lime' to enable them."
        )
        return None

    def ensemble_predict(values):
        frame = pd.DataFrame(values, columns=X_train.columns)
        return sum(
            weight * fitted_models[name].predict(frame)
            for name, weight in zip(ensemble_names, ensemble_weights)
        )

    background = X_train.sample(min(50, len(X_train)), random_state=SEED)
    explanation_data = X_test.sample(min(100, len(X_test)), random_state=SEED)
    explainer = shap.Explainer(ensemble_predict, background)
    shap_values = explainer(explanation_data)

    fig = plt.figure()
    shap.plots.bar(shap_values, max_display=20, show=False)
    plt.title("Mean absolute SHAP value")
    plt.tight_layout()
    plt.savefig(output_dir / "paper_fig_shap_bar.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    fig = plt.figure()
    shap.summary_plot(
        shap_values.values,
        explanation_data,
        show=False,
        max_display=20,
        rng=np.random.default_rng(SEED),
    )
    plt.tight_layout()
    plt.savefig(
        output_dir / "paper_fig_shap_summary.png", dpi=200, bbox_inches="tight"
    )
    plt.close(fig)

    importance = pd.Series(
        np.abs(shap_values.values).mean(axis=0),
        index=explanation_data.columns,
    ).sort_values(ascending=False)
    if "Sleep_Hours" in importance.index:
        rank = importance.index.get_loc("Sleep_Hours") + 1
        print(f"Sleep_Hours SHAP importance rank: {rank} of {len(importance)}")

    lime = LimeTabularExplainer(
        X_train.to_numpy(),
        feature_names=X_train.columns.tolist(),
        mode="regression",
        random_state=SEED,
    )
    instance = X_test.iloc[0].to_numpy()
    explanation = lime.explain_instance(
        instance, ensemble_predict, num_features=min(8, X_train.shape[1])
    )
    fig = explanation.as_pyplot_figure()
    prediction = ensemble_predict(instance.reshape(1, -1))[0]
    plt.title(
        f"LIME explanation (actual={y_test.iloc[0]:.0f}, "
        f"predicted={prediction:.1f})"
    )
    plt.tight_layout()
    plt.savefig(output_dir / "paper_fig_lime.png", dpi=200)
    plt.close(fig)
    return importance

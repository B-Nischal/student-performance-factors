import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import VotingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, train_test_split

from config import (
    PAPER_ALL,
    PAPER_ENSEMBLE_NAMES,
    PAPER_ENSEMBLE_WEIGHTS,
    PAPER_FS,
    SEED,
    TARGET,
)
from evaluation import (
    cross_validate_model,
    fit_simplex_weights,
    metrics_row,
    run_all,
)
from explainability import run_explanations
from experiments import (
    experiment3_regressions,
    grouped_permutation_importance,
)
from models import CatBoostRegressor, XGBRegressor, make_models
from plotting import (
    save_actual_vs_predicted,
    save_comparison_plot,
    save_correlation_plot,
    save_importance_plots,
)
from preprocessing import preprocess, select_correlated_features

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv",
        type=Path,
        default=PROJECT_ROOT / "data" / "StudentPerformanceFactors.csv",
        help="Path to the student performance CSV.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "paper_replication_outputs",
        help="Directory for result tables, plots, and the ZIP archive.",
    )
    parser.add_argument(
        "--skip-explanations",
        action="store_true",
        help="Skip the optional SHAP and LIME calculations.",
    )
    return parser


def load_data(csv_path):
    # Validate the input before starting preprocessing or creating output files.
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {csv_path}. Supply its path with --csv."
        )
    df = pd.read_csv(csv_path)
    if TARGET not in df.columns:
        raise ValueError(f"Required target column {TARGET!r} is missing.")
    print("Shape:", df.shape)
    print("Missing values:\n", df.isna().sum()[df.isna().sum() > 0], "\n")
    print("Scores above 100:", int((df[TARGET] > 100).sum()))
    df[TARGET] = df[TARGET].clip(upper=100)
    return df


def save_tables(output_dir, tables):
    for filename, table in tables.items():
        table.to_csv(output_dir / filename, index=False)


def main():
    args = build_parser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    df = load_data(args.csv)
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED
    )
    X_train, X_test = preprocess(X_train_raw, X_test_raw)
    print(
        f"Predictors: {len(X.select_dtypes(include='number').columns)} numeric, "
        f"{len(X.select_dtypes(exclude='number').columns)} categorical"
    )
    print("Train:", X_train.shape, "| Test:", X_test.shape)

    models = make_models()
    missing_optional = [
        package
        for package, model_class in (
            ("xgboost", XGBRegressor),
            ("catboost", CatBoostRegressor),
        )
        if model_class is None
    ]
    if missing_optional:
        print(
            "Optional model packages not installed; excluded: "
            + ", ".join(missing_optional)
        )

    selected, correlations = select_correlated_features(X_train, y_train)
    save_correlation_plot(correlations, args.output_dir)
    print("Selected features:", selected)

    results_all, fitted_all = run_all(
        X_train, X_test, y_train, y_test, PAPER_ALL, models
    )
    print("\nAll-feature results:\n", results_all.to_string(index=False))
    results_fs, _ = run_all(
        X_train[selected],
        X_test[selected],
        y_train,
        y_test,
        PAPER_FS,
        models,
    )
    print("\nSelected-feature results:\n", results_fs.to_string(index=False))

    cv5 = KFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_predictions, cv_r2, cv_rmse = {}, {}, {}
    for name, model in models.items():
        prediction, fold_r2, fold_rmse = cross_validate_model(
            model, X_train_raw, y_train, cv5
        )
        cv_predictions[name] = prediction
        cv_r2[name] = float(fold_r2.mean())
        cv_rmse[name] = float(fold_rmse.mean())

    top_models = sorted(cv_r2, key=cv_r2.get, reverse=True)[: min(5, len(cv_r2))]
    print("Top models by mean 5-fold training R²:")
    print({name: round(cv_r2[name], 4) for name in top_models})
    tuned_weights = fit_simplex_weights(
        np.column_stack([cv_predictions[name] for name in top_models]),
        y_train.to_numpy(),
    )
    print(
        "Constrained tuned weights:",
        {
            name: float(weight)
            for name, weight in zip(top_models, tuned_weights.round(3))
        },
    )
    tuned_prediction = sum(
        weight * fitted_all[name].predict(X_test)
        for name, weight in zip(top_models, tuned_weights)
    )

    _, selected_fold_r2, selected_fold_rmse = cross_validate_model(
        LinearRegression(), X_train_raw, y_train, cv5, feature_selection=True
    )
    feature_selection_cv = pd.DataFrame(
        [
            {
                "Model": "Linear Regression",
                "Features": "All",
                "Mean R2 (5-fold)": round(cv_r2["Linear Regression"], 4),
                "Mean RMSE (5-fold)": round(cv_rmse["Linear Regression"], 4),
            },
            {
                "Model": "Linear Regression",
                "Features": "Correlation-selected within each fold",
                "Mean R2 (5-fold)": round(float(selected_fold_r2.mean()), 4),
                "Mean RMSE (5-fold)": round(float(selected_fold_rmse.mean()), 4),
            },
        ]
    )
    print(
        "\nLinear Regression feature-selection CV comparison:\n",
        feature_selection_cv.to_string(index=False),
    )

    available_paper_names = [
        name for name in PAPER_ENSEMBLE_NAMES if name in fitted_all
    ]
    available_weights = np.array(
        [
            PAPER_ENSEMBLE_WEIGHTS[PAPER_ENSEMBLE_NAMES.index(name)]
            for name in available_paper_names
        ],
        dtype=float,
    )
    available_weights /= available_weights.sum()
    fixed_prediction = sum(
        weight * fitted_all[name].predict(X_test)
        for name, weight in zip(available_paper_names, available_weights)
    )
    full_paper_ensemble = len(available_paper_names) == len(PAPER_ENSEMBLE_NAMES)
    fixed_name = (
        "Ensemble VR (paper-style weights)"
        if full_paper_ensemble
        else "Partial paper ensemble (available members)"
    )
    if not full_paper_ensemble:
        print(
            "The paper-style ensemble is incomplete; its result will not be "
            "compared against the paper's ensemble metric."
        )

    best_model_name = results_all.iloc[0]["Model"]
    ensemble_results = pd.DataFrame(
        [
            metrics_row(
                f"Best single model ({best_model_name})",
                fitted_all[best_model_name].predict(X_test),
                y_test,
                PAPER_ALL.get(best_model_name),
            ),
            metrics_row(
                fixed_name,
                fixed_prediction,
                y_test,
                PAPER_ALL["Ensemble VR"] if full_paper_ensemble else None,
            ),
            metrics_row(
                "Ensemble VR (constrained weights)",
                tuned_prediction,
                y_test,
            ),
        ]
    )
    print("\nEnsemble results:\n", ensemble_results.to_string(index=False))

    comparison = results_all.copy()
    if full_paper_ensemble:
        fixed_row = ensemble_results.iloc[[1]].copy()
        fixed_row["Model"] = "Ensemble VR"
        comparison = pd.concat([comparison, fixed_row], ignore_index=True)
    save_comparison_plot(comparison, args.output_dir)
    save_actual_vs_predicted(
        fixed_name, y_test, fixed_prediction, tuned_prediction, args.output_dir
    )

    cv10 = KFold(n_splits=10, shuffle=True, random_state=SEED)
    cv_ensemble_name = (
        "Ensemble VR"
        if full_paper_ensemble
        else "Ensemble VR (available members only)"
    )
    paper_cv_models = {
        cv_ensemble_name: VotingRegressor(
            [
                (str(index), models[name])
                for index, name in enumerate(available_paper_names)
            ],
            weights=available_weights,
        ),
        **{
            name: models[name]
            for name in ("SVR", "XGBRegressor", "CatBoost", "Linear Regression")
            if name in models
        },
    }
    cv_rows = []
    for name, model in paper_cv_models.items():
        _, _, fold_rmse = cross_validate_model(model, X_train_raw, y_train, cv10)
        cv_rows.append(
            {
                "Model": name,
                "Mean RMSE (10-fold)": round(float(fold_rmse.mean()), 4),
                "Std": round(float(fold_rmse.std()), 4),
            }
        )
    cv_table = pd.DataFrame(cv_rows)
    print(
        "\n10-fold training CV RMSE (descriptive; overlapping folds are "
        "not independent):\n",
        cv_table.to_string(index=False),
    )

    importance = permutation_importance(
        fitted_all["Linear Regression"],
        X_test,
        y_test,
        n_repeats=20,
        random_state=SEED,
        scoring="r2",
    )
    permutation = (
        pd.DataFrame(
            {
                "Feature": X_test.columns,
                "R2 drop": importance.importances_mean,
                "Std": importance.importances_std,
            }
        )
        .sort_values("R2 drop", ascending=False)
        .reset_index(drop=True)
    )
    experiment2_importance = grouped_permutation_importance(
        fitted_all["Linear Regression"],
        X_train_raw,
        X_test,
        y_test,
    )
    experiment3_coefficients, experiment3_metrics = experiment3_regressions(
        X_train_raw, X_test_raw, y_train, y_test
    )
    print(
        "\nExperiment 2 grouped permutation importance "
        "(original dataset predictors):\n",
        experiment2_importance.to_string(index=False),
    )
    print(
        "\nExperiment 3 single-versus-joint regression coefficients:\n",
        experiment3_coefficients.to_string(index=False),
    )
    print(
        "\nExperiment 3 held-out test metrics:\n",
        experiment3_metrics.to_string(index=False),
    )
    save_importance_plots(
        experiment2_importance, permutation, args.output_dir
    )

    shap_importance = None
    if not args.skip_explanations:
        shap_importance = run_explanations(
            X_train,
            X_test,
            y_test,
            fitted_all,
            available_paper_names,
            available_weights,
            args.output_dir,
        )

    save_tables(
        args.output_dir,
        {
            "table_paper_all_features.csv": results_all,
            "table_paper_feature_selection.csv": results_fs,
            "table_paper_ensemble.csv": ensemble_results,
            "table_paper_cv.csv": cv_table,
            "table_paper_feature_selection_cv.csv": feature_selection_cv,
            "table_paper_perm_importance.csv": permutation,
            "table_experiment2_grouped_importance.csv": experiment2_importance,
            "table_experiment3_coefficients.csv": experiment3_coefficients,
            "table_experiment3_test_metrics.csv": experiment3_metrics,
        },
    )
    if shap_importance is not None:
        shap_importance.to_csv(
            args.output_dir / "table_paper_shap_importance.csv"
        )

    archive = shutil.make_archive(
        str(args.output_dir), "zip", root_dir=args.output_dir
    )
    print(f"\nOutputs saved to {args.output_dir} and {archive}")


if __name__ == "__main__":
    main()

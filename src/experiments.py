import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import r2_score

from config import SEED
from evaluation import scores


def grouped_permutation_importance(
    model, X_train_raw, X_test, y_test, n_repeats=20
):
    # Map encoded categorical columns back to their original dataset field.
    groups = {}
    numeric_columns = X_train_raw.select_dtypes(include="number").columns
    categorical_columns = X_train_raw.select_dtypes(exclude="number").columns

    for column in numeric_columns:
        if column in X_test.columns:
            groups[column] = [column]
    for column in categorical_columns:
        encoded_columns = [
            feature for feature in X_test.columns
            if feature.startswith(f"{column}_")
        ]
        if encoded_columns:
            groups[column] = encoded_columns

    baseline_r2 = r2_score(y_test, model.predict(X_test))
    rng = np.random.default_rng(SEED)
    rows = []
    for feature, columns in groups.items():
        drops = []
        for _ in range(n_repeats):
            shuffled_rows = rng.permutation(len(X_test))
            permuted = X_test.copy()
            permuted.loc[:, columns] = X_test.iloc[shuffled_rows][columns].to_numpy()
            drops.append(
                baseline_r2 - r2_score(y_test, model.predict(permuted))
            )
        rows.append(
            {
                "Feature": feature,
                "R2 drop": float(np.mean(drops)),
                "Std": float(np.std(drops, ddof=1)) if n_repeats > 1 else 0.0,
            }
        )
    return (
        pd.DataFrame(rows)
        .sort_values("R2 drop", ascending=False)
        .reset_index(drop=True)
    )


def _ols_hc3(X, y, predictor_names):
    design = np.column_stack([np.ones(len(X)), X])
    coefficients = np.linalg.lstsq(design, y, rcond=None)[0]
    residuals = y - design @ coefficients
    degrees_freedom = len(y) - design.shape[1]
    if degrees_freedom <= 0:
        raise ValueError("Not enough training rows for the requested regression.")

    bread = np.linalg.pinv(design.T @ design)
    leverage = np.sum((design @ bread) * design, axis=1)
    adjusted_residuals = residuals / np.maximum(1.0 - leverage, 1e-10)
    meat = design.T @ (
        design * np.square(adjusted_residuals)[:, np.newaxis]
    )
    covariance = bread @ meat @ bread
    standard_errors = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    t_statistics = coefficients / standard_errors
    p_values = 2 * stats.t.sf(np.abs(t_statistics), df=degrees_freedom)
    critical_value = stats.t.ppf(0.975, df=degrees_freedom)

    rows = []
    for index, predictor in enumerate(predictor_names, start=1):
        rows.append(
            {
                "Predictor": predictor,
                "Coefficient": coefficients[index],
                "HC3 robust SE": standard_errors[index],
                "95% CI lower": coefficients[index]
                - critical_value * standard_errors[index],
                "95% CI upper": coefficients[index]
                + critical_value * standard_errors[index],
                "p-value": "<1e-300" if p_values[index] == 0 else p_values[index],
            }
        )
    return coefficients, pd.DataFrame(rows)


def experiment3_regressions(X_train_raw, X_test_raw, y_train, y_test):
    predictors = ["Sleep_Hours", "Hours_Studied", "Attendance"]
    missing = [column for column in predictors if column not in X_train_raw]
    if missing:
        raise ValueError(
            "Experiment 3 requires predictor columns: " + ", ".join(missing)
        )

    train = X_train_raw[predictors].copy()
    test = X_test_raw[predictors].copy()
    for column in predictors:
        if not pd.api.types.is_numeric_dtype(train[column]):
            raise TypeError(f"Experiment 3 predictor {column!r} must be numeric.")
        median = train[column].median()
        train[column] = train[column].fillna(median)
        test[column] = test[column].fillna(median)

    y_fit = y_train.to_numpy(dtype=float)
    simple_results = {}
    regression_metrics = []
    for predictor in predictors:
        feature_matrix = train[[predictor]].to_numpy(dtype=float)
        coefficients, table = _ols_hc3(feature_matrix, y_fit, [predictor])
        simple_results[predictor] = table.iloc[0].to_dict()
        prediction = (
            np.column_stack(
                [np.ones(len(test)), test[[predictor]].to_numpy(dtype=float)]
            )
            @ coefficients
        )
        regression_metrics.append(
            {
                "Model": f"Single predictor: {predictor}",
                **scores(y_test, prediction),
            }
        )

    joint_matrix = train[predictors].to_numpy(dtype=float)
    joint_coefficients, joint_table = _ols_hc3(
        joint_matrix, y_fit, predictors
    )
    joint_results = joint_table.set_index("Predictor").to_dict(orient="index")
    comparison_rows = []
    for predictor in predictors:
        single = simple_results[predictor]
        joint = joint_results[predictor]
        single_coefficient = single["Coefficient"]
        joint_coefficient = joint["Coefficient"]
        magnitude_change = (
            100 * (abs(joint_coefficient) / abs(single_coefficient) - 1)
            if not np.isclose(single_coefficient, 0.0)
            else np.nan
        )
        comparison_rows.append(
            {
                "Predictor": predictor,
                "Single coefficient": single_coefficient,
                "Single HC3 robust SE": single["HC3 robust SE"],
                "Single 95% CI lower": single["95% CI lower"],
                "Single 95% CI upper": single["95% CI upper"],
                "Joint adjusted coefficient": joint_coefficient,
                "Joint HC3 robust SE": joint["HC3 robust SE"],
                "Joint 95% CI lower": joint["95% CI lower"],
                "Joint 95% CI upper": joint["95% CI upper"],
                "Joint p-value": joint["p-value"],
                "Magnitude change (%)": magnitude_change,
            }
        )

    joint_prediction = (
        np.column_stack(
            [np.ones(len(test)), test[predictors].to_numpy(dtype=float)]
        )
        @ joint_coefficients
    )
    regression_metrics.append(
        {
            "Model": "Joint predictors: sleep, study time, attendance",
            **scores(y_test, joint_prediction),
        }
    )
    return pd.DataFrame(comparison_rows), pd.DataFrame(regression_metrics)

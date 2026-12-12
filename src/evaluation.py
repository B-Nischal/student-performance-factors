import numpy as np
import pandas as pd
from scipy import optimize
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from preprocessing import preprocess, select_correlated_features


def scores(y_true, prediction):
    return {
        "MAE": mean_absolute_error(y_true, prediction),
        "RMSE": np.sqrt(mean_squared_error(y_true, prediction)),
        "R2": r2_score(y_true, prediction),
    }


def metrics_row(name, prediction, y_test, reference=None):
    result = {
        "Model": name,
        **{key: round(value, 4) for key, value in scores(y_test, prediction).items()},
    }
    result.update(
        {
            "Paper MAE": reference[0] if reference else np.nan,
            "Paper RMSE": reference[1] if reference else np.nan,
            "Paper R2": reference[2] if reference else np.nan,
        }
    )
    return result


def run_all(X_train, X_test, y_train, y_test, paper_reference, models):
    rows, fitted = [], {}
    for name, model in models.items():
        fitted_model = clone(model)
        fitted_model.fit(X_train, y_train)
        fitted[name] = fitted_model
        prediction = fitted_model.predict(X_test)
        reference = paper_reference.get(name)
        rows.append(
            {
                "Model": name,
                **{
                    key: round(value, 4)
                    for key, value in scores(y_test, prediction).items()
                },
                "Paper MAE": reference[0] if reference else np.nan,
                "Paper RMSE": reference[1] if reference else np.nan,
                "Paper R2": reference[2] if reference else np.nan,
            }
        )
    return (
        pd.DataFrame(rows).sort_values("R2", ascending=False).reset_index(drop=True),
        fitted,
    )


def cross_validate_model(model, X, y, cv, feature_selection=False):
    # Keep preprocessing and feature selection inside each fold.
    oof = np.full(len(X), np.nan, dtype=float)
    fold_r2, fold_rmse = [], []
    for train_indices, validation_indices in cv.split(X):
        X_fit_raw = X.iloc[train_indices]
        X_valid_raw = X.iloc[validation_indices]
        y_fit = y.iloc[train_indices]
        y_valid = y.iloc[validation_indices]
        X_fit, X_valid = preprocess(X_fit_raw, X_valid_raw)

        if feature_selection:
            selected, _ = select_correlated_features(X_fit, y_fit)
            X_fit, X_valid = X_fit[selected], X_valid[selected]

        fitted_model = clone(model)
        fitted_model.fit(X_fit, y_fit)
        prediction = fitted_model.predict(X_valid)
        oof[validation_indices] = prediction
        fold_r2.append(r2_score(y_valid, prediction))
        fold_rmse.append(np.sqrt(mean_squared_error(y_valid, prediction)))
    return oof, np.asarray(fold_r2), np.asarray(fold_rmse)


def fit_simplex_weights(oof_predictions, y):
    count = oof_predictions.shape[1]

    def objective(weights):
        residual = oof_predictions @ weights - y
        return float(np.mean(residual**2))

    result = optimize.minimize(
        objective,
        x0=np.full(count, 1.0 / count),
        method="SLSQP",
        bounds=[(0.0, 1.0)] * count,
        constraints={"type": "eq", "fun": lambda weights: weights.sum() - 1.0},
        options={"maxiter": 1000, "ftol": 1e-10},
    )
    if not result.success:
        raise RuntimeError(f"Could not fit ensemble weights: {result.message}")
    return result.x

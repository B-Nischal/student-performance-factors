import numpy as np


SEED = 42
TARGET = "Exam_Score"
CORR_THRESHOLD = 0.15

PAPER_ENSEMBLE_NAMES = [
    "Linear Regression",
    "Ridge",
    "SVR",
    "CatBoost",
    "XGBRegressor",
]
PAPER_ENSEMBLE_WEIGHTS = np.array([7, 7, 1, 1, 1], dtype=float)

# Reference metrics from the paper: (MAE, RMSE, R2).
PAPER_ALL = {
    "Linear Regression": (0.4442, 1.7994, 0.7709),
    "Ridge": (0.4442, 1.7994, 0.7709),
    "XGBRegressor": (1.0102, 2.2431, 0.6440),
    "CatBoost": (0.6403, 1.9437, 0.7327),
    "Random Forest": (1.0721, 2.1575, 0.6707),
    "SVR": (0.5709, 1.8614, 0.7549),
    "KNN": (1.6012, 2.5964, 0.5231),
    "Bagging": (1.2238, 2.3211, 0.6188),
    "Ensemble VR": (0.4430, 1.7981, 0.7716),
}

PAPER_FS = {
    "Linear Regression": (1.2304, 2.2132, 0.6535),
    "Ridge": (1.2304, 2.2132, 0.6535),
    "XGBRegressor": (1.5184, 2.6657, 0.4973),
    "CatBoost": (1.3424, 2.3574, 0.6068),
    "Random Forest": (1.3970, 2.4295, 0.5824),
    "SVR": (1.2417, 2.2329, 0.6473),
    "KNN": (1.4737, 2.4722, 0.5676),
    "Bagging": (1.5547, 2.6638, 0.4980),
    "Ensemble VR": (1.2300, 2.2125, 0.6540),
}

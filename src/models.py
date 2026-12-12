from sklearn.ensemble import (
    AdaBoostRegressor,
    BaggingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR

from config import SEED


try:
    from xgboost import XGBRegressor
except ImportError:
    XGBRegressor = None

try:
    from catboost import CatBoostRegressor
except ImportError:
    CatBoostRegressor = None


def make_models():
    # Keep optional boosted models available only when their packages are installed.
    models = {
        "Linear Regression": LinearRegression(),
        "Ridge": Ridge(alpha=1.0),
        "AdaBoost": AdaBoostRegressor(random_state=SEED),
        "Random Forest": RandomForestRegressor(
            n_estimators=100, random_state=SEED, n_jobs=-1
        ),
        "SVR": SVR(),
        "KNN": KNeighborsRegressor(),
        "Bagging": BaggingRegressor(random_state=SEED, n_jobs=-1),
    }
    if XGBRegressor is not None:
        models["XGBRegressor"] = XGBRegressor(
            n_estimators=100,
            max_depth=3,
            learning_rate=0.1,
            min_child_weight=1,
            gamma=0,
            subsample=0.8,
            random_state=SEED,
            verbosity=0,
        )
    if CatBoostRegressor is not None:
        models["CatBoost"] = CatBoostRegressor(
            iterations=500, random_seed=SEED, verbose=0
        )
    return models

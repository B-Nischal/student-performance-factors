import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from config import CORR_THRESHOLD


def preprocess(train, test):
    train, test = train.copy(), test.copy()
    numeric_columns = train.select_dtypes(include="number").columns.tolist()
    categorical_columns = train.select_dtypes(exclude="number").columns.tolist()

    # Fit imputation values on training rows, then apply them to both partitions.
    for column in numeric_columns:
        median = train[column].median()
        if pd.isna(median):
            median = 0.0
        train[column] = train[column].fillna(median)
        test[column] = test[column].fillna(median)

    for column in categorical_columns:
        train[column] = train[column].astype("object")
        test[column] = test[column].astype("object")
        modes = train[column].mode(dropna=True)
        fill_value = modes.iloc[0] if not modes.empty else "__missing__"
        train[column] = train[column].fillna(fill_value)
        test[column] = test[column].fillna(fill_value)

    if categorical_columns:
        train = pd.get_dummies(
            train, columns=categorical_columns, drop_first=True, dtype=float
        )
        test = pd.get_dummies(
            test, columns=categorical_columns, drop_first=True, dtype=float
        ).reindex(columns=train.columns, fill_value=0.0)

    scaler = StandardScaler()
    X_train = pd.DataFrame(
        scaler.fit_transform(train), columns=train.columns, index=train.index
    )
    X_test = pd.DataFrame(
        scaler.transform(test), columns=train.columns, index=test.index
    )
    return X_train, X_test


def select_correlated_features(X_train, y_train, threshold=CORR_THRESHOLD):
    correlations = X_train.apply(lambda column: column.corr(y_train))
    selected = correlations[correlations.abs() >= threshold].index.tolist()
    if not selected:
        valid = correlations.dropna()
        if valid.empty:
            raise ValueError("Feature selection found no non-constant predictors.")
        selected = [valid.abs().idxmax()]
    return selected, correlations

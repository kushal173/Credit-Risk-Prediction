"""Leakage-safe preprocessing fitted independently inside each CV fold."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


WINSOR_COLUMNS = {
    "amt_income_total", "amt_credit", "amt_annuity", "amt_goods_price",
    "employment_years", "own_car_age",
}


class CreditRiskPreprocessor(BaseEstimator, TransformerMixin):
    """Impute, winsorize, encode and scale using training-fold statistics only."""

    def __init__(self, lower_quantile: float = 0.01, upper_quantile: float = 0.99):
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile

    def fit(self, X: pd.DataFrame, y=None):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("CreditRiskPreprocessor expects a pandas DataFrame.")
        if not 0 <= self.lower_quantile < self.upper_quantile <= 1:
            raise ValueError("Invalid winsorization quantiles.")

        self.feature_columns_ = X.columns.tolist()
        numeric = X.select_dtypes(include=[np.number, "bool"]).columns.tolist()
        self.binary_columns_ = [
            c for c in numeric
            if set(pd.Series(X[c]).dropna().unique()).issubset({0, 1, False, True})
        ]
        self.numeric_columns_ = [c for c in numeric if c not in self.binary_columns_]
        self.categorical_columns_ = [c for c in X.columns if c not in numeric]

        self.numeric_imputer_ = SimpleImputer(strategy="median")
        if self.numeric_columns_:
            numeric_values = self.numeric_imputer_.fit_transform(X[self.numeric_columns_])
            self.winsor_columns_ = [c for c in self.numeric_columns_ if c in WINSOR_COLUMNS]
            self.winsor_indices_ = [self.numeric_columns_.index(c) for c in self.winsor_columns_]
            self.lower_caps_ = np.quantile(numeric_values[:, self.winsor_indices_], self.lower_quantile, axis=0) if self.winsor_indices_ else np.array([])
            self.upper_caps_ = np.quantile(numeric_values[:, self.winsor_indices_], self.upper_quantile, axis=0) if self.winsor_indices_ else np.array([])
            numeric_values = self._clip(numeric_values)
            self.scaler_ = StandardScaler().fit(numeric_values)
        else:
            self.winsor_columns_, self.winsor_indices_ = [], []
            self.lower_caps_, self.upper_caps_ = np.array([]), np.array([])
            self.scaler_ = None

        self.binary_imputer_ = SimpleImputer(strategy="most_frequent")
        if self.binary_columns_:
            self.binary_imputer_.fit(X[self.binary_columns_])

        self.categorical_imputer_ = SimpleImputer(strategy="constant", fill_value="Missing")
        self.encoder_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        if self.categorical_columns_:
            categories = self.categorical_imputer_.fit_transform(X[self.categorical_columns_])
            self.encoder_.fit(categories)
        return self

    def _clip(self, values: np.ndarray) -> np.ndarray:
        values = values.copy()
        if self.winsor_indices_:
            values[:, self.winsor_indices_] = np.clip(
                values[:, self.winsor_indices_], self.lower_caps_, self.upper_caps_
            )
        return values

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        data = X.copy()
        for column in self.feature_columns_:
            if column not in data.columns:
                data[column] = np.nan
        data = data.reindex(columns=self.feature_columns_)
        parts = []

        if self.numeric_columns_:
            values = self.numeric_imputer_.transform(data[self.numeric_columns_])
            values = self._clip(values)
            values = self.scaler_.transform(values)
            parts.append(pd.DataFrame(values, columns=self.numeric_columns_, index=data.index))
        if self.binary_columns_:
            values = self.binary_imputer_.transform(data[self.binary_columns_])
            parts.append(pd.DataFrame(values, columns=self.binary_columns_, index=data.index))
        if self.categorical_columns_:
            categories = self.categorical_imputer_.transform(data[self.categorical_columns_])
            encoded = self.encoder_.transform(categories)
            encoded_names = self.encoder_.get_feature_names_out(self.categorical_columns_)
            parts.append(pd.DataFrame(encoded, columns=encoded_names, index=data.index))

        return pd.concat(parts, axis=1) if parts else pd.DataFrame(index=data.index)

    def get_feature_names_out(self, input_features=None):
        names = list(self.numeric_columns_) + list(self.binary_columns_)
        if self.categorical_columns_:
            names += self.encoder_.get_feature_names_out(self.categorical_columns_).tolist()
        return np.asarray(names, dtype=object)

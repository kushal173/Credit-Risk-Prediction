"""Deterministic feature engineering from the original credit-risk notebook."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


PROPERTY_GROUPS = {
    "apartments": ["apartments_avg", "apartments_medi", "apartments_mode"],
    "basementarea": ["basementarea_avg", "basementarea_medi", "basementarea_mode"],
    "commonarea": ["commonarea_avg", "commonarea_medi", "commonarea_mode"],
    "elevators": ["elevators_avg", "elevators_medi", "elevators_mode"],
    "entrances": ["entrances_avg", "entrances_medi", "entrances_mode"],
    "floorsmax": ["floorsmax_avg", "floorsmax_medi", "floorsmax_mode"],
    "floorsmin": ["floorsmin_avg", "floorsmin_medi", "floorsmin_mode"],
    "landarea": ["landarea_avg", "landarea_medi", "landarea_mode"],
    "livingapartments": ["livingapartments_avg", "livingapartments_medi", "livingapartments_mode"],
    "livingarea": ["livingarea_avg", "livingarea_medi", "livingarea_mode"],
    "nonlivingapartments": ["nonlivingapartments_avg", "nonlivingapartments_medi", "nonlivingapartments_mode"],
    "nonlivingarea": ["nonlivingarea_avg", "nonlivingarea_medi", "nonlivingarea_mode"],
    "years_beginexpluatation": ["years_beginexpluatation_avg", "years_beginexpluatation_medi", "years_beginexpluatation_mode"],
    "years_build": ["years_build_avg", "years_build_medi", "years_build_mode"],
}

DROP_COLUMNS = [
    "fondkapremont_mode", "flag_mobil", "flag_cont_mobile", "flag_email",
    "live_region_not_work_region", "flag_document_4", "flag_document_5",
    "flag_document_10", "flag_document_12", "flag_document_20",
    "obs_60_cnt_social_circle", "def_30_cnt_social_circle",
]


def _column(frame: pd.DataFrame, name: str) -> pd.Series:
    if name in frame.columns:
        return frame[name]
    return pd.Series(np.nan, index=frame.index, dtype="float64")


class CreditFeatureEngineer(BaseEstimator, TransformerMixin):
    """Apply notebook-derived transformations and preserve a stable feature schema."""

    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("CreditFeatureEngineer expects a pandas DataFrame.")
        data = X.copy()
        data.columns = data.columns.str.strip().str.lower()
        data.drop(columns=["sk_id_curr", *DROP_COLUMNS], errors="ignore", inplace=True)

        # Convert the Home Credit day offsets to interpretable years.
        day_mapping = {
            "days_birth": "age_years",
            "days_employed": "employment_years",
            "days_registration": "registration_years",
            "days_id_publish": "id_publish_years",
        }
        for source, destination in day_mapping.items():
            if source in data.columns:
                data[destination] = data[source].abs() / 365.0
                data.drop(columns=source, inplace=True)
        if "days_last_phone_change" in data.columns:
            data["days_last_phone_change"] = data["days_last_phone_change"].abs() / 365.0

        # Financial ratios and external-score aggregates from the original notebook.
        income = _column(data, "amt_income_total")
        credit = _column(data, "amt_credit")
        annuity = _column(data, "amt_annuity")
        goods = _column(data, "amt_goods_price")
        family = _column(data, "cnt_fam_members")
        data["credit_income_ratio"] = credit / (income + 1)
        data["annuity_income_ratio"] = annuity / (income + 1)
        data["credit_goods_ratio"] = credit / (goods + 1)
        data["income_per_person"] = income / (family + 1)
        ext = pd.concat([_column(data, c) for c in ("ext_source_1", "ext_source_2", "ext_source_3")], axis=1)
        data["ext_source_mean"] = ext.mean(axis=1)
        data["ext_source_min"] = ext.min(axis=1)

        # Aggregate related property measurements and remove their source columns.
        for group, columns in PROPERTY_GROUPS.items():
            values = pd.concat([_column(data, c) for c in columns], axis=1)
            data[f"{group}_combined"] = values.mean(axis=1)
            data.drop(columns=columns, errors="ignore", inplace=True)

        if "employment_years" in data.columns:
            data.loc[data["employment_years"] > 100, "employment_years"] = np.nan
        return data.replace([np.inf, -np.inf], np.nan)

    def fit(self, X: pd.DataFrame, y=None):
        transformed = self._transform(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.feature_columns_ = transformed.columns.tolist()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        transformed = self._transform(X)
        # At inference, omitted source fields are restored as missing so fitted
        # imputers and the trained model receive the exact training-time schema.
        for column in self.feature_columns_:
            if column not in transformed.columns:
                transformed[column] = np.nan
        return transformed.reindex(columns=self.feature_columns_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.feature_columns_, dtype=object)

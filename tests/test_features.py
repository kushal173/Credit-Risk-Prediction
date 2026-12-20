import numpy as np
import pandas as pd

from credit_risk.features import CreditFeatureEngineer
from credit_risk.preprocessing import CreditRiskPreprocessor


def sample_frame():
    return pd.DataFrame({
        "SK_ID_CURR": [1, 2, 3, 4],
        "AMT_INCOME_TOTAL": [100000.0, 200000.0, 150000.0, 120000.0],
        "AMT_CREDIT": [300000.0, 400000.0, 250000.0, 200000.0],
        "AMT_ANNUITY": [15000.0, 20000.0, 12000.0, 10000.0],
        "AMT_GOODS_PRICE": [280000.0, 380000.0, 230000.0, 180000.0],
        "CNT_FAM_MEMBERS": [2.0, 4.0, 3.0, 2.0],
        "DAYS_BIRTH": [-12000, -15000, -18000, -10000],
        "DAYS_EMPLOYED": [-1000, -2000, -3000, -500],
        "EXT_SOURCE_1": [0.2, 0.5, 0.7, 0.4],
        "EXT_SOURCE_2": [0.3, 0.6, 0.8, 0.5],
        "EXT_SOURCE_3": [0.4, 0.7, 0.9, 0.6],
        "FLAG_OWN_CAR": ["Y", "N", "Y", "N"],
        "FLAG_DOCUMENT_2": [0, 1, 0, 0],
    })


def test_feature_engineering_adds_expected_features_and_drops_identifier():
    transformed = CreditFeatureEngineer().fit_transform(sample_frame())
    assert "sk_id_curr" not in transformed.columns
    assert "age_years" in transformed.columns
    assert "employment_years" in transformed.columns
    assert "credit_income_ratio" in transformed.columns
    assert "ext_source_mean" in transformed.columns
    assert np.isclose(transformed.loc[0, "credit_income_ratio"], 3.0)


def test_preprocessor_preserves_rows_and_produces_finite_values():
    engineered = CreditFeatureEngineer().fit_transform(sample_frame())
    preprocessor = CreditRiskPreprocessor().fit(engineered.iloc[:3])
    transformed = preprocessor.transform(engineered.iloc[3:])
    assert transformed.shape[0] == 1
    assert np.isfinite(transformed.to_numpy(dtype=float)).all()

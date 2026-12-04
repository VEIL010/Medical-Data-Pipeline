"""Issue #2: categories must encode the same way for the UCI download and a query CSV."""
from __future__ import annotations

import io

import numpy as np
import pandas as pd

from preprocess import make_preprocessor, prepare_columns


def _onehot_sum(transformer, encoded, column):
    names = list(transformer.get_feature_names_out())
    return sum(v for name, v in zip(names, encoded) if name.startswith(column + "_"))


def test_heart_thal_float_training_matches_integer_query():
    rng = np.random.default_rng(0)
    n = 60
    # The UCI download stores thal/ca as floats with NaN for missing values.
    train = pd.DataFrame({
        "age": rng.integers(30, 80, n), "trestbps": rng.integers(95, 185, n),
        "chol": rng.integers(130, 380, n), "thalach": rng.integers(70, 195, n),
        "oldpeak": rng.uniform(0, 4, n), "ca": rng.choice([0.0, 1.0, 2.0, 3.0, np.nan], n),
        "sex": rng.choice([0, 1], n), "cp": rng.choice([1, 2, 3, 4], n),
        "fbs": rng.choice([0, 1], n), "restecg": rng.choice([0, 1, 2], n),
        "exang": rng.choice([0, 1], n), "slope": rng.choice([1, 2, 3], n),
        "thal": rng.choice([3.0, 6.0, 7.0, np.nan], n),
    })
    transformer = make_preprocessor("heart").fit(prepare_columns(train, "heart"))
    query = pd.read_csv(io.StringIO(
        "age,trestbps,chol,thalach,oldpeak,ca,sex,cp,fbs,restecg,exang,slope,thal\n"
        "52,145,240,130,1.0,0,1,2,0,0,0,1,3\n"), keep_default_na=False, na_values=["?", ""])
    encoded = transformer.transform(prepare_columns(query, "heart"))[0]
    for column in ("thal", "cp", "slope", "sex"):
        assert _onehot_sum(transformer, encoded, column) == 1.0, column


def test_diabetes_none_text_matches_downloaded_missing():
    rng = np.random.default_rng(1)
    n = 60

    def with_missing(values):
        # The UCI download turns the word "None" (test not taken) into NaN.
        return pd.Series(rng.choice(["NA", *values], n)).replace("NA", np.nan)

    train = pd.DataFrame({
        "age": rng.choice(["[50-60)", "[60-70)"], n), "time_in_hospital": rng.integers(1, 14, n),
        "num_lab_procedures": rng.integers(5, 90, n), "num_procedures": rng.integers(0, 6, n),
        "num_medications": rng.integers(1, 40, n), "number_outpatient": rng.integers(0, 3, n),
        "number_emergency": rng.integers(0, 3, n), "number_inpatient": rng.integers(0, 3, n),
        "number_diagnoses": rng.integers(1, 9, n), "admission_type_id": rng.choice([1, 2, 3], n),
        "max_glu_serum": with_missing([">200", ">300", "Norm"]),
        "A1Cresult": with_missing([">7", ">8", "Norm"]),
        "insulin": rng.choice(["No", "Steady", "Up", "Down"], n),
        "change": rng.choice(["No", "Ch"], n), "diabetesMed": rng.choice(["No", "Yes"], n),
    })
    transformer = make_preprocessor("diabetes").fit(prepare_columns(train, "diabetes"))
    query = pd.read_csv("sample_queries/diabetes_query_example.csv",
                        keep_default_na=False, na_values=["?", ""])
    encoded = transformer.transform(prepare_columns(query, "diabetes"))[0]
    for column in ("max_glu_serum", "A1Cresult", "admission_type_id", "insulin"):
        assert _onehot_sum(transformer, encoded, column) == 1.0, column
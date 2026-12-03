"""Synthetic offline regression tests for both datasets; UCI download not needed."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from preprocess import prepare_columns, pad_and_normalize, run


def fake_heart(rows: int = 80) -> pd.DataFrame:
    rng = np.random.default_rng(23)
    return pd.DataFrame({
        "age": rng.integers(30, 85, rows),
        "trestbps": rng.integers(95, 185, rows),
        "chol": rng.integers(130, 380, rows),
        "thalach": rng.integers(70, 195, rows),
        "oldpeak": rng.uniform(0, 4, rows),
        "ca": rng.choice([0, 1, 2, 3, "?"], rows),
        "sex": rng.choice([0, 1], rows),
        "cp": rng.choice([1, 2, 3, 4], rows),
        "fbs": rng.choice([0, 1], rows),
        "restecg": rng.choice([0, 1, 2], rows),
        "exang": rng.choice([0, 1], rows),
        "slope": rng.choice([1, 2, 3], rows),
        "thal": rng.choice([3, 6, 7, "?"], rows),
        "num": rng.integers(0, 5, rows),
    })


def fake_diabetes(rows: int = 160) -> pd.DataFrame:
    rng = np.random.default_rng(11)
    data = {
        "age": rng.choice(["[30-40)", "[40-50)", "[50-60)", "[60-70)", "[70-80)"], rows),
        "time_in_hospital": rng.integers(1, 15, rows),
        "num_lab_procedures": rng.integers(5, 100, rows),
        "num_procedures": rng.integers(0, 7, rows),
        "num_medications": rng.integers(1, 40, rows),
        "number_outpatient": rng.integers(0, 5, rows),
        "number_emergency": rng.integers(0, 4, rows),
        "number_inpatient": rng.integers(0, 5, rows),
        "number_diagnoses": rng.integers(1, 15, rows),
        "admission_type_id": rng.integers(1, 9, rows),
        "max_glu_serum": rng.choice(["None", "Norm", ">200", ">300"], rows),
        "A1Cresult": rng.choice(["None", "Norm", ">7", ">8"], rows),
        "insulin": rng.choice(["No", "Steady", "Up", "Down"], rows),
        "change": rng.choice(["No", "Ch"], rows),
        "diabetesMed": rng.choice(["Yes", "No"], rows),
        "encounter_id": np.arange(rows),
        "patient_nbr": 10_000 + np.arange(rows),
        "readmitted": rng.choice(["NO", "<30", ">30"], rows),
    }
    frame = pd.DataFrame(data)
    frame.loc[0, "age"] = "?"
    frame["num_medications"] = frame["num_medications"].astype(object)
    frame.loc[1, "num_medications"] = "?"
    frame.loc[2, "insulin"] = "?"
    return frame


def test_diabetes_age_and_no_leakage() -> None:
    frame = fake_diabetes(40)
    frame.loc[3, "age"] = "[50-60)"
    features = prepare_columns(frame, dataset="diabetes")
    assert features.loc[3, "age"] == 55.0
    assert pd.isna(features.loc[0, "age"])
    assert pd.isna(features.loc[1, "num_medications"])
    assert features.loc[2, "insulin"] == "__MISSING__"
    assert set(["encounter_id", "patient_nbr", "readmitted"]).isdisjoint(features.columns)
    assert len(features.columns) == 15


def test_diabetes_pipeline_and_heart_unchanged(tmp_path: Path) -> None:
    source = tmp_path / "diabetes.csv"
    fake_diabetes().to_csv(source, index=False)
    folder = run(csv_path=str(source), dataset="diabetes", sample_size=120,
                 query_count=20, output_dir=tmp_path / "out_diabetes")
    database = np.load(folder / "database.npy")
    queries = np.load(folder / "queries.npy")
    meta = json.loads((folder / "metadata.json").read_text())
    assert database.shape[0] == 100 and queries.shape[0] == 20
    assert database.shape[1] == queries.shape[1]
    assert database.shape[1] >= meta["encoded_dimension"]
    assert database.shape[1] & (database.shape[1] - 1) == 0
    assert np.allclose(np.linalg.norm(database, axis=1), 1.0)
    assert np.allclose(np.linalg.norm(queries, axis=1), 1.0)
    assert len(pd.read_csv(folder / "plaintext_topk.csv")) == 100
    assert meta["dataset"] == "diabetes" and meta["source_uci_id"] == 296
    assert not meta["outcome_label_used_as_feature"]
    assert pd.read_csv(folder / "database_ids.csv")["record_id"].iloc[0] == "D00001"
    transformer = joblib.load(folder / "preprocessor.joblib")
    reencoded = transformer.transform(prepare_columns(fake_diabetes().iloc[[4]], "diabetes"))
    vec = pad_and_normalize(reencoded, meta["padded_dimension"])
    assert vec.shape == (1, meta["padded_dimension"])
    assert np.allclose(np.linalg.norm(vec, axis=1), 1.0)

    heart_src = tmp_path / "heart.csv"
    fake_heart().to_csv(heart_src, index=False)
    heart_folder = run(csv_path=str(heart_src), query_count=10, output_dir=tmp_path / "out_heart")
    assert np.load(heart_folder / "database.npy").shape == (70, 32)
    assert json.loads((heart_folder / "metadata.json").read_text())["dataset"] == "heart"


def test_diabetes_rejects_32d_if_too_small(tmp_path: Path) -> None:
    source = tmp_path / "diabetes.csv"
    fake_diabetes().to_csv(source, index=False)
    with pytest.raises(ValueError, match="too small"):
        run(csv_path=str(source), dataset="diabetes", pad_to=32,
            query_count=20, output_dir=tmp_path / "out")


def test_invalid_dataset_and_required_features() -> None:
    with pytest.raises(ValueError, match="Unknown dataset"):
        prepare_columns(pd.DataFrame(), dataset="other")
    with pytest.raises(ValueError, match="Missing Diabetes"):
        prepare_columns(pd.DataFrame({"age": ["[50-60)"]}), dataset="diabetes")

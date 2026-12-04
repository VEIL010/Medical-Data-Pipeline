"""UCI Heart Disease / Diabetes 130-US Hospitals preprocessing for HE cosine search.

Both datasets use the same fit-on-database-only transformer, L2 normalization,
and output schema. Query/DB vectors are still PLAINTEXT here: the encryption
boundary is the client-side BlindMatchCore, not this data preparation program.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, normalize

DATASETS = {
    "heart": {
        "uci_id": 45,
        "title": "Heart Disease",
        "numeric": ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"],
        "categorical": ["sex", "cp", "fbs", "restecg", "exang", "slope", "thal"],
        "excluded": ["num", "target"],
        "id_prefix": "H",
    },
    "diabetes": {
        "uci_id": 296,
        "title": "Diabetes 130-US Hospitals (1999–2008)",
        "numeric": [
            "age", "time_in_hospital", "num_lab_procedures", "num_procedures",
            "num_medications", "number_outpatient", "number_emergency",
            "number_inpatient", "number_diagnoses",
        ],
        "categorical": [
            "admission_type_id", "max_glu_serum", "A1Cresult",
            "insulin", "change", "diabetesMed",
        ],
        "excluded": ["encounter_id", "patient_nbr", "readmitted", "target"],
        "id_prefix": "D",
    },
}



# Compatibility aliases used by existing Heart Disease integrations.
UCI_ID = DATASETS["heart"]["uci_id"]
NUMERIC_COLUMNS = DATASETS["heart"]["numeric"]
CATEGORICAL_COLUMNS = DATASETS["heart"]["categorical"]
INPUT_COLUMNS = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS
EXCLUDED_COLUMNS = DATASETS["heart"]["excluded"]


def _spec(dataset: str) -> dict:
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset {dataset!r}; choose one of: {', '.join(DATASETS)}")
    return DATASETS[dataset]


def load_dataset(csv_path: str | None, dataset: str = "heart") -> pd.DataFrame:
    """Load local CSV (offline) or download the selected UCI dataset."""
    spec = _spec(dataset)
    if csv_path:
        path = Path(csv_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"CSV file not found: {path}")
        return pd.read_csv(path, low_memory=False, keep_default_na=False, na_values=["?", ""])
    try:
        from ucimlrepo import fetch_ucirepo
    except ImportError as exc:
        raise SystemExit("Install dependencies: python -m pip install -r requirements.txt") from exc
    print(f"Downloading UCI {spec['title']} (ID {spec['uci_id']}) ...")
    return fetch_ucirepo(id=spec["uci_id"]).data.features.copy()


def _diabetes_age_midpoint(series: pd.Series) -> pd.Series:
    """Convert decade bands such as '[50-60)' to 55; preserve numeric ages.

    The released dataset stores age in decades, *not* an exact patient age.
    Unknown or malformed age values become NaN and are imputed on the DB fit.
    """
    def parse(value: object) -> float:
        if pd.isna(value):
            return float("nan")
        s = str(value).strip()
        match = re.fullmatch(r"[\[(]\s*(\d+(?:\.\d+)?)\s*[-,]\s*(\d+(?:\.\d+)?)\s*[\])]", s)
        if match:
            low, high = float(match.group(1)), float(match.group(2))
            return (low + high) / 2 if high > low else float("nan")
        try:
            return float(s)
        except (ValueError, TypeError):
            return float("nan")
    return series.map(parse).astype("float64")

NONE_IS_CATEGORY = {"max_glu_serum", "A1Cresult"}

def _canonical_category(value: object) -> str:
    """Spell each category the same way however it was loaded (issue #2).

    The UCI download gives numbers such as 3.0 (with NaN for missing), while a query CSV
    gives "3"; both must become "3" or the one-hot encoder sees an unknown category and
    silently outputs all zeros.
    """
    if pd.isna(value):
        return "__MISSING__"
    text = str(value).strip()
    if text in ("", "?") or text.lower() == "nan":
        return "__MISSING__"
    try:
        number = float(text)
    except ValueError:
        return text
    return str(int(number)) if number.is_integer() else text

def prepare_columns(raw: pd.DataFrame, dataset: str = "heart") -> pd.DataFrame:
    """Select permitted features and make missing/type handling consistent."""
    spec = _spec(dataset)
    frame = raw.copy()
    frame.columns = frame.columns.astype(str).str.strip()
    frame = frame.replace(r"^\s*\?\s*$", np.nan, regex=True)
    frame = frame.replace(r"^\s*$", np.nan, regex=True)
    frame = frame.drop(columns=spec["excluded"], errors="ignore")
    required = spec["numeric"] + spec["categorical"]
    missing = [c for c in required if c not in frame.columns]
    if missing:
        raise ValueError(f"Missing {spec['title']} columns: {missing}")
    frame = frame.loc[:, required].copy()

    for column in spec["numeric"]:
        if dataset == "diabetes" and column == "age":
            frame[column] = _diabetes_age_midpoint(frame[column])
        else:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    for column in spec["categorical"]:
        frame[column] = frame[column].map(_canonical_category)
        if dataset == "diabetes" and column in NONE_IS_CATEGORY:
            # In the released diabetes data "None" means "test not taken". The UCI download
            # turns that word into a missing value, while a CSV keeps it as text, so map both
            # to the same "None" category.
            frame[column] = frame[column].replace("__MISSING__", "None")
    return frame


def make_preprocessor(dataset: str = "heart") -> ColumnTransformer:
    spec = _spec(dataset)
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float64)),
    ])
    return ColumnTransformer([
        ("numeric", numeric, spec["numeric"]),
        ("categorical", categorical, spec["categorical"]),
    ], remainder="drop", sparse_threshold=0, verbose_feature_names_out=False)


def pad_and_normalize(vectors: np.ndarray, final_dimension: int) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float64)
    if vectors.ndim != 2 or not len(vectors):
        raise ValueError("Expected a nonempty 2D matrix")
    if vectors.shape[1] > final_dimension:
        raise ValueError(
            f"Data has {vectors.shape[1]} encoded features; --pad-to {final_dimension} "
            "is too small. Try --pad-to 64/128 or omit --pad-to for automatic padding."
        )
    if vectors.shape[1] < final_dimension:
        vectors = np.pad(vectors, ((0, 0), (0, final_dimension - vectors.shape[1])))
    vectors = normalize(vectors, norm="l2", axis=1)
    if not np.all(np.isfinite(vectors)):
        raise ValueError("Non-finite vectors detected")
    if np.any(np.linalg.norm(vectors, axis=1) < 1e-12):
        raise ValueError("At least one query/record is a zero vector after encoding")
    return vectors


def save_topk(
    database: np.ndarray,
    queries: np.ndarray,
    db_ids: list[str],
    query_ids: list[str],
    top_k: int,
    output_csv: Path,
) -> None:
    """For L2 normalized vectors, cosine similarity is a dot product."""
    scores = queries @ database.T
    rows = []
    for i, query_id in enumerate(query_ids):
        top = np.argsort(-scores[i], kind="stable")[:min(top_k, len(db_ids))]
        for rank, j in enumerate(top, start=1):
            rows.append({
                "query_id": query_id,
                "rank": rank,
                "record_id": db_ids[j],
                "cosine_similarity": round(float(scores[i, j]), 8),
            })
    pd.DataFrame(rows).to_csv(output_csv, index=False)


def run(
    csv_path: str | None = None,
    sample_size: int = 0,
    query_count: int = 20,
    pad_to: int | None = None,
    top_k: int = 5,
    seed: int = 42,
    output_dir: Path | None = None,
    dataset: str = "heart",
) -> Path:
    spec = _spec(dataset)
    raw = load_dataset(csv_path, dataset=dataset)
    print(f"Loaded {spec['title']}: {len(raw):,} records")
    frame = prepare_columns(raw, dataset=dataset)
    if sample_size < 0:
        raise ValueError("--sample-size must be >= 0")
    if sample_size:
        frame = frame.sample(n=min(sample_size, len(frame)), random_state=seed)
    frame = frame.reset_index(drop=True)
    if not 1 <= query_count < len(frame):
        raise ValueError(f"--query-count must be 1..{len(frame)-1}")
    if top_k < 1:
        raise ValueError("--top-k must be at least 1")
    if pad_to is not None and pad_to < 0:
        raise ValueError("--pad-to must be >= 0")

    shuffled = np.random.default_rng(seed).permutation(len(frame))
    query_rows = frame.iloc[shuffled[:query_count]].reset_index(drop=True)
    db_rows = frame.iloc[shuffled[query_count:]].reset_index(drop=True)

    # Fit on DATABASE ONLY, never on held-out queries.
    transformer = make_preprocessor(dataset)
    db_encoded = np.asarray(transformer.fit_transform(db_rows), dtype=np.float64)
    query_encoded = np.asarray(transformer.transform(query_rows), dtype=np.float64)
    encoded_dimension = db_encoded.shape[1]
    # Backward compatible: Heart Disease defaults to 32D.
    # Diabetes defaults to the next power of two, usually 64D, but not guaranteed.
    requested_pad_to = (32 if dataset == "heart" else 0) if pad_to is None else pad_to
    final_dimension = requested_pad_to or (1 << (encoded_dimension - 1).bit_length())
    if requested_pad_to and (requested_pad_to & (requested_pad_to - 1)):
        raise ValueError("--pad-to must be 0 (auto) or a power of two")
    database = pad_and_normalize(db_encoded, final_dimension)
    queries = pad_and_normalize(query_encoded, final_dimension)

    prefix = spec["id_prefix"]
    db_ids = [f"{prefix}{i:05d}" for i in range(1, len(database) + 1)]
    query_ids = [f"Q{i:05d}" for i in range(1, len(queries) + 1)]
    output_dir = Path(output_dir) if output_dir is not None else Path("data/processed") / dataset
    output_dir.mkdir(parents=True, exist_ok=True)

    np.save(output_dir / "database.npy", database)
    np.save(output_dir / "queries.npy", queries)
    np.savetxt(output_dir / "database_vectors.csv", database, delimiter=",", fmt="%.12g")
    np.savetxt(output_dir / "query_vectors.csv", queries, delimiter=",", fmt="%.12g")
    pd.DataFrame({"record_id": db_ids}).to_csv(output_dir / "database_ids.csv", index=False)
    pd.DataFrame({"query_id": query_ids}).to_csv(output_dir / "query_ids.csv", index=False)
    joblib.dump(transformer, output_dir / "preprocessor.joblib")
    save_topk(database, queries, db_ids, query_ids, top_k, output_dir / "plaintext_topk.csv")

    metadata = {
        "dataset": dataset,
        "dataset_title": spec["title"],
        "source_uci_id": spec["uci_id"],
        "registered_records": len(database),
        "query_records": len(queries),
        "numeric_columns": spec["numeric"],
        "categorical_columns": spec["categorical"],
        "excluded_columns": spec["excluded"],
        "encoded_dimension": int(encoded_dimension),
        "padded_dimension": int(final_dimension),
        "zero_padding_adds_medical_information": False,
        "normalization": "L2 after imputation, scaling and one-hot encoding",
        "dtype": "float64",
        "csv_has_header": False,
        "outcome_label_used_as_feature": False,
        "top_k": top_k,
        "seed": seed,
        "clinical_validity": "NOT established; cosine similarity is mathematical similarity only",
    }
    if dataset == "diabetes":
        metadata["age_conversion"] = "Decade interval midpoint; this is not an exact age"
        metadata["row_unit"] = "hospital encounter; may be multiple encounters per patient"
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Registered: {database.shape}; queries: {queries.shape}")
    print(f"Encoded dimension: {encoded_dimension}; final dimension: {final_dimension}")
    print(f"Saved to: {output_dir.resolve()}")
    return output_dir


def cli() -> None:
    parser = argparse.ArgumentParser(description="CyperCare | Heart Disease and Diabetes preprocessing")
    parser.add_argument("--dataset", choices=tuple(DATASETS), default="heart")
    parser.add_argument("--csv", dest="csv_path", type=str, default=None,
                        help="Optional local CSV; otherwise download the chosen dataset from UCI")
    parser.add_argument("--sample-size", type=int, default=0, help="0 = all records")
    parser.add_argument("--query-count", type=int, default=20)
    parser.add_argument("--pad-to", type=int, default=None,
                        help="0 = auto next power of two; default Heart=32, Diabetes=auto")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Default: data/processed/<dataset>")
    args = parser.parse_args()
    try:
        run(**vars(args))
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    cli()

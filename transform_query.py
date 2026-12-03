"""Transform new Heart or Diabetes inputs with the already fitted transformer.

Only load trusted local joblib artifacts created by your team.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from preprocess import DATASETS, pad_and_normalize, prepare_columns


def main() -> None:
    parser = argparse.ArgumentParser(description="Transform a new Heart/Diabetes query")
    parser.add_argument("--csv", type=Path, required=True, help="CSV containing the chosen dataset's input columns")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed/heart"))
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    metadata = json.loads((args.data_dir / "metadata.json").read_text(encoding="utf-8"))
    dataset = metadata["dataset"]
    if dataset not in DATASETS:
        parser.error(f"Unknown dataset in metadata: {dataset!r}")
    transformer = joblib.load(args.data_dir / "preprocessor.joblib")  # trusted files only
    raw = pd.read_csv(args.csv, low_memory=False, keep_default_na=False, na_values=["?", ""])
    features = prepare_columns(raw, dataset=dataset)
    encoded = np.asarray(transformer.transform(features), dtype=np.float64)
    vectors = pad_and_normalize(encoded, metadata["padded_dimension"])

    destination = args.out or args.data_dir / "new_query_vectors.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(destination, vectors, delimiter=",", fmt="%.12g")
    print(f"Saved {len(vectors)} {dataset} query vectors ({vectors.shape[1]}D) -> {destination}")
    print("PLAINTEXT: encrypt on the trusted client before sending to the search server.")


if __name__ == "__main__":
    main()

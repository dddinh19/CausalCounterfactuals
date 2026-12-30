"""Independently re-encode and score exported Adult rows from their CSV values."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from dice_ml.utils.neuralnetworks import AdvancedNet


DATASET = Path(__file__).resolve().parents[1] / "datasets" / "adult.csv"
RAW = ("age workclass fnlwgt education education-num matiral-status occupation "
       "relationship race sex capital-gain capital-loss hours-per-week native-country class").split()
NUMERIC = ["age", "education-num", "hours-per-week"]
CATEGORIES = ["workclass", "matiral-status", "occupation", "relationship", "race", "sex", "native-country"]
FEATURES = NUMERIC + CATEGORIES
FIXED = ["age", "race", "sex", "native-country"]
SUPPORT = ["matiral-status", "relationship", "sex"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def reference_split(validation=False):
    data = pd.read_csv(DATASET, names=RAW, skipinitialspace=True, na_values="?")
    data = data[FEATURES + ["class"]].dropna()
    train, heldout = train_test_split(data, test_size=0.2, random_state=1, stratify=data["class"])
    if validation:
        train, heldout = train_test_split(train, test_size=0.1, random_state=42, stratify=train["class"])
        # Determine coverage against the original inner split before moving any rows.
        covered = pd.DataFrame({f: heldout[f].isin(train[f]) for f in CATEGORIES}).all(axis=1)
        train = pd.concat([train, heldout.loc[~covered]])
        heldout = heldout.loc[covered]
    return train[FEATURES], heldout[FEATURES]


def read_rows(path, metadata):
    rows = pd.read_csv(path)
    missing = set(FEATURES + metadata) - set(rows.columns)
    require(not missing, f"{path.name} lacks {sorted(missing)}")
    require(not rows.isna().any().any(), f"Missing values in {path.name}")
    require(np.isfinite(rows.select_dtypes(include=np.number)).all().all(), f"Nonfinite values in {path.name}")
    for name in NUMERIC + metadata:
        values = pd.to_numeric(rows[name], errors="raise")
        require(np.isfinite(values).all() and (values % 1 == 0).all(),
                f"Expected finite integers in {path.name} column {name}")
        rows[name] = values
    return rows


def encode(rows, train, columns):
    # Reconstruct the training vocabulary and numeric ranges independently of DiCE.
    values = rows[FEATURES].copy()
    for name in CATEGORIES:
        levels = sorted(train[name].unique())
        require(values[name].isin(levels).all(), f"Unknown category for {name}")
        values[name] = pd.Categorical(values[name], categories=levels)
    for name in NUMERIC:
        lo, hi = train[name].min(), train[name].max()
        require(values[name].between(lo, hi).all(), f"Out of training range for {name}")
        values[name] = (values[name] - lo) / (hi - lo)
    encoded = pd.get_dummies(values, columns=CATEGORIES)
    require(encoded.columns.tolist() == columns, "Encoded columns differ from training order")
    return torch.from_numpy(encoded.to_numpy(dtype=np.float32))


@torch.inference_mode()
def verify(directory):
    cfg = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    for key in ("n_queries", "requested", "max_draws"):
        require(type(cfg[key]) is int and cfg[key] > 0, f"Invalid {key}")
    queries = read_rows(directory / "queries.csv", ["query_id", "source", "target", "draws", "found"])
    cfs = read_rows(directory / "counterfactuals.csv", ["query_id", "prediction"])
    validation = cfg.get("validation", False)
    require(type(validation) is bool, "Invalid validation flag")
    require(cfg.get("fixed") == FIXED and cfg.get("support") == SUPPORT, "Unexpected Adult constraints")
    train, test = reference_split(validation)
    require(cfg.get("train_rows", len(train)) == len(train), "Training size differs from split")
    n = cfg["n_queries"]
    require(n <= len(test) and np.array_equal(np.sort(queries.query_id), np.arange(1, n + 1)),
            "Expected each query ID exactly once from the held-out prefix")
    queries = queries.sort_values("query_id").set_index("query_id")
    require(np.array_equal(queries[FEATURES].values, test[FEATURES].iloc[:n].values),
            "Query values differ from the held-out inputs")
    require(cfs.query_id.isin(queries.index).all(), "Candidate without a query")
    require(not cfs.duplicated(["query_id"] + FEATURES).any(), "Duplicate decoded row within a query")
    counts = cfs.query_id.value_counts().reindex(queries.index, fill_value=0)
    require((counts == queries.found).all(), "Returned counts differ from exported candidates")
    require(queries.draws.between(1, cfg["max_draws"]).all(), "Invalid per-query draw count")
    require((counts <= queries.draws).all() and (counts <= cfg["requested"]).all(),
            "Too many candidates for the reported budget")

    complete = counts == cfg["requested"]
    require((queries.draws[~complete] == cfg["max_draws"]).all(), "Incomplete set below draw limit")
    aligned = queries.loc[cfs.query_id]
    require(np.array_equal(cfs[FIXED].values, aligned[FIXED].values), "A fixed feature changed")
    if len(cfs):
        observed = pd.MultiIndex.from_frame(train[SUPPORT])
        require(pd.MultiIndex.from_frame(cfs[SUPPORT]).isin(observed).all(),
                "An exported feature combination is absent from the training set")

    inputs = encode(queries, train, cfg["columns"])
    outputs = encode(cfs, train, cfg["columns"])
    model = AdvancedNet(inputs)
    model.load_state_dict(torch.load(directory / "classifier.pt", weights_only=True, map_location="cpu"))
    model.eval()
    scores = model(torch.cat((inputs, outputs)))
    require(torch.isfinite(scores).all(), "Classifier produced invalid scores")
    labels = scores.argmax(dim=1).numpy()
    require(np.array_equal(labels[:n], queries.source), "Incorrect source labels")
    require(np.array_equal(1 - labels[:n], queries.target), "Expected opposite targets")
    require(np.array_equal(labels[n:], cfs.prediction), "Stale prediction after decoding")
    require(np.array_equal(labels[n:], aligned.target), "A returned candidate missed its target")

    summary_file = directory / "summary.json"
    if summary_file.exists():
        summary = json.loads(summary_file.read_text(encoding="utf-8"))
        expected = {"evaluation_rows": len(test), "queries": n, "verified_candidates": len(cfs),
                    "complete": complete.sum(), "partial": (~complete & (counts > 0)).sum(),
                    "empty": (counts == 0).sum(), "median_draws": queries.draws.median()}
        for source in (0, 1):
            group = queries.source == source
            expected[f"from_{source}"] = {"queries": group.sum(), "complete": complete[group].sum()}
        for key, value in expected.items():
            require(summary.get(key) == value, f"Summary mismatch for {key}")
    print(f"Verified {len(cfs)} distinct prediction changes across {n} queries.")
    print(f"Complete sets {complete.sum()}/{n}, partial {(~complete & (counts > 0)).sum()}, "
          f"empty {(counts == 0).sum()}.")
    for source in (0, 1):
        group = queries.source == source
        print(f"{source} -> {1 - source}  {complete[group].sum()}/{group.sum()} complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    verify(parser.parse_args().directory)

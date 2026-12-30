"""Train and evaluate the Adult conditional VAE without running anything on import."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset

import dice_ml
from dice_ml.explainer_interfaces.feasible_model_approx import FeasibleModelApprox
from dice_ml.utils.causal_graph import CausalGraph
from dice_ml.utils.neuralnetworks import AdvancedNet, train_and_save_model

DATASET = Path(__file__).resolve().parents[1] / "datasets" / "adult.csv"
# Keep the original spelling of matiral-status for compatibility with the published example.
RAW = ("age workclass fnlwgt education education-num matiral-status occupation "
       "relationship race sex capital-gain capital-loss hours-per-week native-country class").split()
NUMERIC = ["age", "education-num", "hours-per-week"]
FIXED = ["age", "race", "sex", "native-country"]
SUPPORT = ["matiral-status", "relationship", "sex"]


def load_data(path=DATASET):
    frame = pd.read_csv(path, names=RAW, skipinitialspace=True, na_values="?")
    frame = frame.drop(columns=["capital-loss", "capital-gain", "education", "fnlwgt"]).dropna()
    frame["class"] = frame["class"].map({"<=50K": 0, ">50K": 1})
    if frame["class"].isna().any():
        raise ValueError("Unexpected Adult income label")
    return frame


def split_data(validation=False):
    df = load_data()
    train, test = train_test_split(df, test_size=.2, random_state=1, stratify=df["class"])
    if validation:
        # Keep unique categories in the training partition so encoding is defined.
        train, test = train_test_split(train, test_size=.1, random_state=42, stratify=train["class"])
        categorical = df.columns.difference(NUMERIC + ["class"])
        missing = [~test[f].isin(train[f]) for f in categorical]
        move = np.logical_or.reduce(missing)
        train, test = pd.concat([train, test[move]]), test[~move]
    return train, test


def build(train, cfg, folder, *, reuse=None):
    seed = cfg["seed"]
    np.random.seed(seed)
    torch.manual_seed(seed)
    data = dice_ml.Data(dataframe=train, data_name="adult", continuous_features=NUMERIC,
                        outcome_name="class")
    encoded = data.one_hot_encode_data(data.data_df)
    data.create_ohe_params(encoded)
    matrix = data.normalize_data(encoded).loc[:, data.ohe_encoded_feature_names]
    x = torch.tensor(matrix.to_numpy(dtype=np.float32))
    y = torch.tensor(train["class"].to_numpy(), dtype=torch.long)
    graph = CausalGraph.fit(data, roots=FIXED, seed=seed)
    if reuse is None:
        model = train_and_save_model(TensorDataset(x, y), x, None, cfg["classifier_epochs"])
    else:
        model = AdvancedNet(x)
        model.load_state_dict(torch.load(reuse/"classifier.pt", map_location="cpu", weights_only=True))
        model.eval()
    torch.manual_seed(seed)
    generator = FeasibleModelApprox(
        data, SimpleNamespace(model=model), adj_matrix=graph, epochs=cfg["epochs"],
        fixed=cfg["fixed"], support=cfg["support"],
        save_path=(reuse or folder)/"generator.pt",
    )
    if not torch.equal(generator.space.encode(train.drop(columns="class")), x):
        raise ValueError("Training and inference encodings disagree")
    generator.train(pre_trained=reuse is not None)
    torch.save(model.state_dict(), folder/"classifier.pt")
    if reuse is not None:
        torch.save(generator.cf_vae.state_dict(), folder/"generator.pt")
    else:
        pd.DataFrame(generator.history).to_csv(folder/"loss.csv", index=False)
        print(f"Trained on {len(train)} rows. Final weighted loss terms {generator.history[-1]}")
    return generator


@torch.inference_mode()
def evaluate(generator, test, cfg, folder):
    rows = test.drop(columns="class")
    prob = generator.pred_model(generator.space.encode(rows)).detach().numpy()
    torch.manual_seed(cfg["sampling_seed"])
    queries, cfs = generator.sample_many(
        rows.iloc[:cfg["n_queries"]], cfg["requested"], max_draws=cfg["max_draws"],
        mc_dropout=cfg["mc_dropout"])
    queries.to_csv(folder/"queries.csv", index=False)
    cfs.to_csv(folder/"counterfactuals.csv", index=False)
    complete = queries.found == cfg["requested"]
    summary = {
        "evaluation_rows": len(test),
        "classifier_accuracy": accuracy_score(test["class"], prob.argmax(1)),
        "classifier_auc": roc_auc_score(test["class"], prob[:, 1]),
        "queries": len(queries),
        "complete": int(complete.sum()),
        "partial": int((~complete & (queries.found > 0)).sum()),
        "empty": int((queries.found == 0).sum()),
        "verified_candidates": len(cfs),
        "median_draws": float(queries.draws.median()),
    }
    for label in (0, 1):
        mask = queries.source == label
        summary[f"from_{label}"] = {"queries": int(mask.sum()), "complete": int((complete & mask).sum())}
    if len(cfs):
        # Compare feature columns only. A distinct row can differ by a single numeric edit.
        features = generator.data_interface.feature_names
        origins = queries.set_index("query_id").loc[cfs.query_id, features].reset_index(drop=True)
        changed = (origins.to_numpy() != cfs[features].to_numpy()).sum(axis=1)
        summary["mean_changed_features"] = float(changed.mean())
        cats = generator.data_interface.categorical_feature_names
        distinct_cats = cfs.drop_duplicates(["query_id"] + cats).groupby("query_id").size()
        summary["mean_category_patterns_per_query"] = float(
            distinct_cats.reindex(queries.query_id, fill_value=0).mean())
        a = generator.space.encode(origins)
        b = generator.space.encode(cfs[features])
        summary["mean_squared_residual_change"] = generator.cf_vae.causal_loss(b, a).item()
    (folder/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(queries[["query_id", "source", "target", "draws", "found"]].head(10).to_string(index=False))
    if len(queries) == 1:
        print(cfs.to_string(index=False))
    print(json.dumps(summary, indent=2))
    print(f"Run saved in {folder.resolve()}")


def positive(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--max-queries", type=positive, default=1)
    group.add_argument("--all", action="store_true")
    parser.add_argument("--total-cfs", type=positive, default=10)
    parser.add_argument("--max-draws", type=positive, default=2000, help="Budget per input row")
    parser.add_argument("--seed", type=int, default=42, help="Training seed")
    parser.add_argument("--sampling-seed", type=int, default=1)
    parser.add_argument("--epochs", type=positive, default=25)
    parser.add_argument("--classifier-epochs", type=positive, default=50)
    parser.add_argument("--validation", action="store_true", help="Evaluate an inner training split")
    parser.add_argument("--no-mc-dropout", action="store_true")
    parser.add_argument("--reuse", type=Path, help="Load models from a previous run")
    parser.add_argument("--output", type=Path, help="New directory, defaults to a unique directory under runs")
    args = parser.parse_args()
    torch.set_num_threads(1)
    train, test = split_data(args.validation)
    if not args.all and args.max_queries > len(test):
        parser.error(f"Only {len(test)} rows available in the evaluation split")
    cfg = dict(seed=args.seed, sampling_seed=args.sampling_seed, fixed=FIXED, support=SUPPORT,
               validation=args.validation, train_rows=len(train), requested=args.total_cfs,
               n_queries=len(test) if args.all else args.max_queries, max_draws=args.max_draws,
               mc_dropout=not args.no_mc_dropout, epochs=args.epochs,
               classifier_epochs=args.classifier_epochs)
    if args.reuse:
        previous = json.loads((args.reuse/"config.json").read_text())
        if previous["validation"] != cfg["validation"] or previous["train_rows"] != len(train):
            parser.error("The saved run was fitted on a different split")
        for key in ("seed", "epochs", "classifier_epochs"):
            cfg[key] = previous[key]
    if args.output:
        folder = args.output
        if folder.exists():
            parser.error("Use a new output directory to preserve the existing run")
        folder.mkdir(parents=True)
    else:
        from tempfile import mkdtemp
        root = Path(__file__).resolve().parents[1]/"runs"
        root.mkdir(exist_ok=True)
        folder = Path(mkdtemp(prefix="adult-", dir=root))
    generator = build(train, cfg, folder, reuse=args.reuse)
    cfg["columns"] = generator.space.columns
    if args.reuse and previous["columns"] != cfg["columns"]:
        raise ValueError("Incompatible feature order in saved run")
    (folder/"config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    evaluate(generator, test, cfg, folder)


if __name__ == "__main__":
    main()

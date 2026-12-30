"""Conditional counterfactual generator for binary classifiers."""
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from dice_ml import diverse_counterfactuals as exp
from dice_ml.explainer_interfaces.explainer_base import ExplainerBase
from dice_ml.utils.feature_space import FeatureSpace
from dice_ml.utils.helpers import get_base_gen_cf_initialization


class SamplingLimitError(RuntimeError):
    """Strict callers can inspect the verified partial result after exhausting the budget."""

    def __init__(self, message, result):
        super().__init__(message)
        self.result = result


@contextmanager
def decoder_sampling(model, enabled):
    """Temporarily sample decoder dropout. Never update BatchNorm running statistics."""
    states = [(layer, layer.training) for layer in model.modules()]
    try:
        model.eval()
        if enabled:
            for layer in model.decoder_mean.modules():
                if isinstance(layer, torch.nn.Dropout):
                    layer.train()
        yield
    finally:
        for layer, state in states:
            layer.training = state


class FeasibleBaseVAE(ExplainerBase):
    def __init__(self, data_interface, model_interface, **kwargs):
        super().__init__(data_interface)
        self.pred_model = model_interface.model
        data = self.data_interface
        data.one_hot_encoded_data = data.one_hot_encode_data(data.data_df)
        data.create_ohe_params(data.one_hot_encoded_data)
        self.space = FeatureSpace(data, kwargs.get("fixed", ()), kwargs.get("support", ()))
        self.encoded_size = kwargs.get("encoded_size", 30)
        self.epochs = kwargs.get("epochs", 25)
        self.batch_size = kwargs.get("batch_size", 512)
        self.mc_samples = kwargs.get("mc_samples", 6)
        self.margin = kwargs.get("margin", 0.7)
        self.validity_reg = kwargs.get("validity_reg", 3.0)
        self.causal_reg = kwargs.get("causal_reg", 0.25)
        self.proximity_reg = kwargs.get("proximity_reg", 0.2)
        self.kl_reg = kwargs.get("kl_reg", 0.03)
        self.diversity_reg = kwargs.get("diversity_reg", 0.5)
        self.save_path = kwargs.get("save_path")
        if self.mc_samples < 2 or self.epochs < 1 or self.batch_size < 2:
            raise ValueError("Need at least two draws and two rows per batch, and a positive epoch count")
        graph = kwargs.get("adj_matrix")
        if graph is None:
            graph = torch.zeros(len(self.space.columns), len(self.space.columns))
        params = data.get_data_params_for_gradient_dice()
        (self.vae_train_dataset, self.normalise_weights,
         self.cf_vae, self.cf_vae_optimizer) = get_base_gen_cf_initialization(
            data, self.encoded_size, graph, params[4], params[5], self.margin,
            self.validity_reg, self.epochs, kwargs.get("wm1", 1e-4),
            kwargs.get("wm2", 1e-4), kwargs.get("wm3", 1e-4), kwargs.get("lr", 0.003))
        self.history = []

    def diversity_loss(self, projected, proposal, x):
        """Use hard distances forward and soft distances for gradients through ties."""
        soft = proposal.clone()
        soft[..., self.space.fixed] = x[..., self.space.fixed]

        def separation(rows):
            num, cat = self.space.distance(rows[1:], rows[:-1])
            return 0.1 * num + cat

        continuous = separation(soft)
        gap = separation(projected).detach() + (continuous - continuous.detach())
        return F.relu(1.5 - gap).mean()

    def loss_terms(self, out, x, target):
        """All values here already have the weights used by the optimizer."""
        mean, log_var = out["mean"], out["log_var"]
        q = self.space.project(x, out["x_pred"], straight_through=True)
        n, batch, dim = q.shape
        score = getattr(self.pred_model, "logits", self.pred_model)(q.reshape(-1, dim))
        diff = (score[:, 1] - score[:, 0]).reshape(n, batch)
        margin_loss = F.relu(self.margin - (2 * target - 1) * diff)
        # Balance the two target directions, including batches containing only one.
        validity = torch.stack([margin_loss[:, target == c].mean() for c in target.unique()]).mean()
        num, cat = self.space.distance(q, x)
        # Adjacent independent draws form a linear-cost sample of within-query pairs.
        # The hinge stops rewarding edits once the pair reaches the separation margin.
        return {
            "validity": self.validity_reg * validity,
            "proximity": self.proximity_reg * (0.05 * num + cat).mean(),
            "causal": self.causal_reg * self.cf_vae.causal_loss(q, x),
            "kl": self.kl_reg * 0.5 * (mean.square() + log_var.exp() - log_var - 1).mean(),
            "diversity": self.diversity_reg * self.diversity_loss(q, out["x_pred"], x),
        }

    def compute_loss(self, model_out, x, target_label):
        return sum(self.loss_terms(model_out, x, target_label).values())

    def _constraint_loss(self, proposals, x, constraints):
        """Optional directional penalties for the legacy train API."""
        total = x.new_zeros(())
        for kind, features, direction in constraints:
            if kind == 1:
                for f in features:
                    idx = self.space.index[f]
                    change = proposals[..., idx] - x[:, idx]
                    total = total + (F.relu(-direction * change) if direction else change.abs()).mean()
            else:
                for a, b in features:
                    da = proposals[..., self.space.index[a]] - x[:, self.space.index[a]]
                    db = proposals[..., self.space.index[b]] - x[:, self.space.index[b]]
                    total = total + F.relu(-direction * da * db).mean()
        return total

    def train(self, pre_trained=False, *, constraints=None, constraint_reg=0.0):
        self.pred_model.eval()
        if pre_trained:
            if self.save_path is None:
                raise ValueError("Provide save_path to load a fitted generator")
            self.cf_vae.load_state_dict(torch.load(self.save_path, map_location="cpu", weights_only=True))
            self.cf_vae.eval()
            return
        features = torch.tensor(self.vae_train_dataset[:, :-1].astype(np.float32))
        if len(features) < 2:
            raise ValueError("Need at least two training rows")
        loader = torch.utils.data.DataLoader(features, batch_size=self.batch_size, shuffle=True)
        predictor_flags = [p.requires_grad for p in self.pred_model.parameters()]
        self.pred_model.requires_grad_(False)
        self.cf_vae.train()
        self.history = []
        try:
            for epoch in range(self.epochs):
                totals = {}
                for x in loader:
                    self.cf_vae_optimizer.zero_grad(set_to_none=True)
                    target = 1 - self.pred_model(x).argmax(1)
                    out = self.cf_vae(x, target, samples=self.mc_samples)
                    terms = self.loss_terms(out, x, target)
                    if constraints:
                        terms["constraints"] = constraint_reg * self._constraint_loss(
                            out["x_pred"], x, constraints)
                    loss = sum(terms.values())
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Non-finite counterfactual training loss")
                    loss.backward()
                    self.cf_vae_optimizer.step()
                    for name, value in terms.items():
                        totals[name] = totals.get(name, 0.) + value.detach().item() * len(x)
                row = {k: v / len(features) for k, v in totals.items()}
                self.history.append(dict(epoch=epoch+1, total=sum(row.values()), **row))
        finally:
            for p, flag in zip(self.pred_model.parameters(), predictor_flags):
                p.requires_grad_(flag)
            self.cf_vae.eval()
        if self.save_path is not None:
            Path(self.save_path).parent.mkdir(parents=True, exist_ok=True)
            torch.save(self.cf_vae.state_dict(), self.save_path)

    def _generate_counterfactuals(self, query_instance, total_CFs, desired_class="opposite", **kwargs):
        return self.generate_counterfactuals(query_instance, total_CFs, desired_class, **kwargs)

    @torch.inference_mode()
    def sample_many(self, rows, total_CFs, desired_class="opposite", *,
                    max_draws=2000, draw_batch=100, mc_dropout=True):
        """Return per-query counts and verified rows. Shortfalls are explicit, never padded."""
        if min(total_CFs, max_draws, draw_batch) < 1 or len(rows) == 0:
            raise ValueError("Supply at least one query and positive draw and result counts")
        if desired_class not in ("opposite", 0, 1):
            raise ValueError("The binary target must be 'opposite', 0 or 1")
        x = self.space.encode(rows)
        scores = self.pred_model(x)
        if not torch.isfinite(scores).all():
            raise ValueError("Non-finite source prediction")
        source = scores.argmax(1)
        target = 1 - source if desired_class == "opposite" else torch.full_like(source, desired_class)
        if (source == target).any():
            raise ValueError("The requested target is already the predicted class")
        accepted = [dict() for _ in rows.index]
        draws = np.zeros(len(x), dtype=int)
        with decoder_sampling(self.cf_vae, mc_dropout):
            for start in range(0, len(x), 10):
                active = list(range(start, min(start + 10, len(x))))
                for offset in range(0, max_draws, draw_batch):
                    if not active:
                        break
                    n = min(draw_batch, max_draws - offset)
                    ids = torch.as_tensor(active)
                    proposal = self.cf_vae(x[ids], target[ids], samples=n)["x_pred"]
                    final = self.space.project(x[ids], proposal)
                    flat = final.flatten(0, 1)
                    scores = self.pred_model(flat)
                    valid = scores.argmax(1) == target[ids].repeat(n)
                    valid &= torch.isfinite(scores).all(1)
                    valid &= torch.isfinite(proposal.flatten(0, 1)).all(1)
                    valid &= self.space.supported(flat)
                    valid &= torch.isfinite(flat).all(1)
                    valid = valid.reshape(n, len(ids))
                    for j, i in enumerate(active):
                        draws[i] = offset + n
                        for t in torch.where(valid[:, j])[0].tolist():
                            row = final[t, j].numpy()
                            # Numerical tuple equality also treats -0.0 and 0.0 as equal.
                            accepted[i].setdefault(tuple(row.tolist()), row.copy())
                            if len(accepted[i]) == total_CFs:
                                draws[i] = offset + t + 1
                                break
                    active = [i for i in active if len(accepted[i]) < total_CFs]

        counts = np.array([len(bucket) for bucket in accepted])
        queries = rows[self.data_interface.feature_names].reset_index(drop=True).copy()
        queries.insert(0, "query_id", np.arange(1, len(rows) + 1))
        queries = queries.assign(source=source.numpy(), target=target.numpy(), draws=draws, found=counts)
        features = self.data_interface.feature_names
        if not counts.sum():
            return queries, pd.DataFrame(columns=["query_id", *features, "prediction"])
        values = np.stack([r for bucket in accepted for r in bucket.values()])
        owners = np.repeat(np.arange(len(rows)), counts)
        decoded = self.data_interface.get_inverse_ohe_min_max_normalized_data(values.copy())
        # Treat display encoding as the source of truth even if the codec changes.
        encoded = self.space.encode(decoded)
        scores = self.pred_model(encoded)
        if not torch.isfinite(scores).all():
            raise RuntimeError("Non-finite classifier score on displayed rows")
        actual = scores.argmax(1)
        if not torch.equal(actual, target[owners]) or not self.space.supported(encoded).all():
            raise RuntimeError("Displayed candidates failed independent label or support checks")
        lock = self.space.fixed
        if not torch.equal(encoded[:, lock], x[owners][:, lock]):
            raise RuntimeError("Display conversion changed a fixed feature")
        decoded.insert(0, "query_id", owners + 1)
        if decoded.duplicated(["query_id", *features]).any():
            raise RuntimeError("Display conversion produced duplicate rows")
        return queries, decoded.assign(prediction=actual.numpy())

    def generate_counterfactuals(self, query_instance, total_CFs, desired_class="opposite",
                                 *, strict=True, **kwargs):
        """Single-query DiCE API. For a table, use sample_many so no row is discarded."""
        rows = self.data_interface.prepare_query_instance(query_instance)
        if len(rows) != 1:
            raise ValueError("Use sample_many for multiple queries")
        q, found = self.sample_many(rows, total_CFs, desired_class, **kwargs)
        name = self.data_interface.outcome_name
        original = q[self.data_interface.feature_names].copy()
        original[name] = q["source"]
        result = exp.CounterfactualExamples(
            data_interface=self.data_interface, test_instance_df=original,
            final_cfs_df=found.drop(columns="query_id").rename(columns={"prediction": name}),
            posthoc_sparsity_param=None, desired_class=desired_class)
        result.draws = int(q.draws.iat[0])
        if strict and len(found) < total_CFs:
            raise SamplingLimitError(
                f"Verified {len(found)}/{total_CFs} distinct rows in {result.draws} draws", result)
        return result

    def _distances(self, test_data, train_data, diameter, limit):
        """Legacy distance diagnostics, evaluated only on verified pairs."""
        q, cfs = self.sample_many(test_data, 1, max_draws=limit)
        original = q[q.found > 0]
        features = self.data_interface.feature_names
        inputs = original[features].reset_index(drop=True)
        outputs = cfs[features]
        euclidean = mahalanobis = float("nan")
        if len(inputs):
            a, b = self.space.encode(inputs), self.space.encode(outputs)
            delta = a - b
            if diameter is None and len(a) > 1:
                diameter = torch.pdist(a).max().item()
            if diameter and diameter > 0:
                euclidean = delta.norm(dim=1).mean().item() / diameter
            train = self.space.encode(train_data[features])
            inv_cov = torch.linalg.pinv(torch.cov(train.T).reshape(train.shape[1], -1))
            mahalanobis = ((delta @ inv_cov) * delta).sum(-1).clamp_min(0).sqrt().mean().item()
        return (outputs, list(cfs.prediction.to_numpy()[:, None]),
                list(original.source.to_numpy()[:, None]), inputs,
                100 * len(inputs) / len(q), euclidean, mahalanobis)

    def plot_counterfactuals(self, test_data, train_data):
        return self._distances(test_data, train_data, None, 100)

    def plot_counterfactuals_diabete(self, test_data, train_data, diameter):
        result = self._distances(test_data.iloc[:1], train_data, diameter, 50)
        return (*result[:4], int(bool(result[4])), *result[5:])

"""Residuals of the training-set LiNGAM model in the original feature space."""

import numpy as np
import torch
from lingam import DirectLiNGAM


class CausalGraph(torch.nn.Module):
    """Map normalized, one-hot rows to one standardized residual per feature.

    LiNGAM uses B[child, parent]. For row vectors, unscaled residuals are
    (x @ H + offset) @ (I - B.T), where H restores the numeric ranges and
    maps each group of indicators to a single training-set class mean.
    The graph is a modeling assumption. Exogenous nodes still need explicit
    value constraints in the generator when those fields must stay fixed.
    """

    def __init__(self, node_names, adjacency, feature_map, offset, training_values):
        super().__init__()
        self.node_names = tuple(node_names)
        self.n_nodes = len(node_names)
        operator = np.eye(self.n_nodes) - adjacency.T
        residuals = training_values @ operator
        scale = residuals.std(axis=0)
        scale[scale < 1e-12] = 1.0

        # Collapse the two affine maps once. Only the 10 original equations
        # contribute, irrespective of the number of one-hot categories.
        transform = (feature_map @ operator) / scale
        bias = (offset @ operator - residuals.mean(axis=0)) / scale
        self.register_buffer("transform", torch.as_tensor(transform, dtype=torch.float32))
        self.register_buffer("bias", torch.as_tensor(bias, dtype=torch.float32))
        self.register_buffer("adjacency", torch.as_tensor(adjacency, dtype=torch.float32))
        self.register_buffer("child_mask", self.adjacency.ne(0).any(dim=1))

    @classmethod
    def fit(cls, data, roots, seed=42):
        """Fit only on the public DiCE training frame, using named input columns."""
        names = data.continuous_feature_names + data.categorical_feature_names
        columns = data.ohe_encoded_feature_names
        frame = data.data_df
        roots = set(roots)
        if roots.difference(names):
            raise ValueError(f"Unknown graph roots: {sorted(roots.difference(names))}")
        if len(set(columns)) != len(columns):
            raise ValueError("Ambiguous one-hot column names")
        positions = {name: i for i, name in enumerate(columns)}
        feature_map = np.zeros((len(columns), len(names)))
        offset = np.zeros(len(names))
        values = np.empty((len(frame), len(names)))
        for j, name in enumerate(names):
            if name in data.continuous_feature_names:
                v = frame[name].to_numpy(dtype=float)
                offset[j] = v.min()
                feature_map[positions[name], j] = v.max() - v.min()
                values[:, j] = v
            else:
                means = frame.groupby(name, observed=True)[data.outcome_name].mean()
                values[:, j] = frame[name].map(means).to_numpy(dtype=float)
                for category, mean in means.items():
                    feature_map[positions[f"{name}_{category}"], j] = mean

        if not np.isfinite(values).all():
            raise ValueError("Graph features must be finite")
        # Constant nodes cannot be used in DirectLiNGAM regressions. Keep
        # their positions as isolated nodes even if an encoding is constant.
        active = np.flatnonzero(np.ptp(values, axis=0) > 0)
        adjacency = np.zeros((len(names), len(names)))
        if len(active) > 1 and any(names[j] not in roots for j in active):
            prior = np.full_like(adjacency, -1, dtype=int)
            for root in roots:
                prior[names.index(root), :] = 0
            np.fill_diagonal(prior, -1)
            subset = np.ix_(active, active)
            model = DirectLiNGAM(prior_knowledge=prior[subset], random_state=seed)
            model.fit(values[:, active])
            adjacency[subset] = model.adjacency_matrix_
        return cls(names, adjacency, feature_map, offset, values)

    def forward(self, x):
        """Return standardized graph residuals, including roots, for conditioning."""
        return x @ self.transform + self.bias

    def loss(self, x_cf, x):
        """Mean squared residual change on children, zero for an edgeless graph."""
        # Centering and the feature offsets cancel in a difference.
        change = (x_cf - x) @ self.transform
        squared = change.square() * self.child_mask
        return squared.sum(dim=-1).mean() / self.child_mask.sum().clamp_min(1)

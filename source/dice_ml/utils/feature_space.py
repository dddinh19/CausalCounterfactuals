"""Map both training and inference proposals to the same displayable feature space."""
import torch
from torch.nn import functional as F


class FeatureSpace:
    def __init__(self, data, fixed=(), support=()):
        self.data = data
        self.columns = list(data.ohe_encoded_feature_names)
        self.numeric = [i for i, f in enumerate(self.columns) if f in data.continuous_feature_names]
        self.groups = dict(zip(data.categorical_feature_names, data.get_encoded_categorical_feature_indexes()))
        self.index = {self.columns[i]: [i] for i in self.numeric}
        self.index.update(self.groups)
        if sorted(sum(self.index.values(), [])) != list(range(len(self.columns))):
            raise ValueError("Ambiguous feature groups")
        self.fixed = sorted(i for f in fixed for i in self.index[f])
        names = [self.columns[i] for i in self.numeric]
        frame = data.data_df
        self.lo = torch.tensor([float(frame[f].min()) for f in names])
        self.span = torch.tensor([float(frame[f].max()) for f in names]) - self.lo
        precision = data.get_decimal_precisions(output_type="dict")
        self.factor = torch.tensor([10.0 ** precision[f] for f in names])
        self.support = [self.groups[f] for f in support]
        if self.support:
            training = self.encode(frame[data.feature_names])
            self.allowed = self.combination(training).unique()

    def encode(self, rows):
        frame = self.data.get_ohe_min_max_normalized_data(rows).loc[:, self.columns]
        values = torch.tensor(frame.to_numpy(dtype="float32"))
        if not torch.isfinite(values).all():
            raise ValueError("Non-finite input features")
        for g in self.groups.values():
            if not (values[:, g].sum(1) == 1).all():
                raise ValueError("Unknown or missing category")
        return values

    def combination(self, x):
        key = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)
        for g in self.support:
            key = key * len(g) + x[:, g].argmax(1)
        return key

    def supported(self, x):
        if not self.support:
            return torch.ones(len(x), dtype=torch.bool, device=x.device)
        return torch.isin(self.combination(x), self.allowed.to(x.device))

    def project(self, x, proposal, *, straight_through=False):
        """Freeze columns, choose one level per group, and round in the original units."""
        soft = proposal.clone()
        soft[..., self.fixed] = x[..., self.fixed]
        with torch.no_grad():
            hard = soft.clone()
            for g in self.groups.values():
                hard[..., g] = F.one_hot(soft[..., g].argmax(-1), len(g)).to(soft.dtype)
            lo, span, factor = (a.to(soft) for a in (self.lo, self.span, self.factor))
            raw = soft[..., self.numeric].clamp(0, 1) * span + lo
            raw = (raw.double() * factor).round() / factor
            hard[..., self.numeric] = ((raw - lo) / span.masked_fill(span == 0, 1)).to(soft.dtype)
            hard[..., self.fixed] = x[..., self.fixed]
        if straight_through:
            return hard + (soft - soft.detach())
        return hard

    def distance(self, a, b):
        """Numeric absolute changes in original units and one unit per changed category."""
        delta = (a - b).abs()
        numeric = (delta[..., self.numeric] * self.span.to(delta)).sum(-1)
        # Every differing pair of one-hot vectors contributes exactly two nonzero entries.
        categorical = sum(delta[..., g].sum(-1) * 0.5 for g in self.groups.values())
        return numeric, categorical

"""Graph-conditioned explainer with the original DiCE training call signature."""
import torch
from sklearn.ensemble import RandomForestRegressor

from dice_ml.explainer_interfaces.feasible_base_vae import FeasibleBaseVAE


class FeasibleModelApprox(FeasibleBaseVAE):
    def train_rf_model(self, dataset, col_name_A, col_name_B):
        x = dataset[col_name_A].values
        y = dataset[col_name_B].values
        regr = RandomForestRegressor(max_depth=2, random_state=0)
        regr.fit(x.reshape(-1, 1), y)
        return regr

    def compute_penalty_term_rf(self, x_pred, col_name_X, col_name_Y, rf_model, dataset):
        with torch.no_grad():
            col_idx_X = dataset.columns.get_loc(col_name_X)
            col_idx_Y = dataset.columns.get_loc(col_name_Y)
            expected_Y = rf_model.predict(x_pred[:, col_idx_X].cpu().numpy().reshape(-1, 1))
            expected_Y = torch.from_numpy(expected_Y).float().to(x_pred.device).detach()

        diff = x_pred[:, col_idx_Y] - expected_Y
        penalty_term = torch.sum(diff ** 2)
        return penalty_term

    def train(self, constraints=None, constraint_reg=0., dataset=None, pre_trained=False):
        # Always resolve constraint names against the fitted feature schema.
        if dataset is not None and list(dataset.columns) != self.space.columns:
            raise ValueError("Constraint dataset does not match the training feature order")
        return super().train(pre_trained=pre_trained, constraints=constraints,
                             constraint_reg=constraint_reg)

"""Small, offline regression tests for the counterfactual training and acceptance rules."""
import unittest
from types import SimpleNamespace

import pandas as pd
import torch

import dice_ml
from dice_ml.explainer_interfaces.feasible_base_vae import SamplingLimitError, decoder_sampling
from dice_ml.explainer_interfaces.feasible_model_approx import FeasibleModelApprox
from dice_ml.utils.feature_space import FeatureSpace
from dice_ml.utils.neuralnetworks import AdvancedNet


class SectorClassifier(torch.nn.Module):
    def forward(self, rows):
        return rows[:, 1:]


class Draws(torch.nn.Module):
    """Repeat a known sequence of proposal vectors, one per draw for each input."""

    def __init__(self, values):
        super().__init__()
        self.decoder_mean = torch.nn.Sequential(torch.nn.Dropout())
        self.values = torch.tensor(values, dtype=torch.float32)
        self.n = 0

    def forward(self, x, target, samples):
        ids = torch.arange(self.n, self.n + samples) % len(self.values)
        self.n += samples
        return {"x_pred": self.values[ids, None].expand(-1, len(x), -1)}


class ExampleTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        frame = pd.DataFrame({"age": [20, 40, 60, 80], "sector": ["A", "B", "B", "A"],
                              "class": [0, 1, 1, 0]})
        self.data = dice_ml.Data(dataframe=frame, continuous_features=["age"], outcome_name="class")
        self.query = frame.iloc[[0]].drop(columns="class")
        self.gen = FeasibleModelApprox(self.data, SimpleNamespace(model=SectorClassifier()), epochs=1)

    def test_query_retains_numeric_and_all_categories(self):
        encoded = self.data.get_ohe_min_max_normalized_data(self.query)
        self.assertEqual(encoded.values.tolist(), [[0, 1, 0]])
        raw = pd.DataFrame({"age": [20.75], "sector": ["A"]})
        self.assertEqual(self.data.one_hot_encode_data(raw).loc[0, "age"], 20.75)

    def test_sampling_stops_exactly_at_the_budget_and_reports_shortfall(self):
        self.gen.cf_vae = Draws([[1, .8, .2]])
        with self.assertRaises(SamplingLimitError) as err:
            self.gen.generate_counterfactuals(self.query, 2, max_draws=101, draw_batch=20)
        self.assertEqual(self.gen.cf_vae.n, 101)
        self.assertTrue(err.exception.result.final_cfs_df.empty)

    def test_partial_results_and_duplicate_values_after_rounding(self):
        self.gen.cf_vae = Draws([[.501, 0, 1], [.502, 0, 1]])
        result = self.gen.generate_counterfactuals(self.query, 2, max_draws=9, strict=False)
        self.assertEqual(result.final_cfs_df.values.tolist(), [[50, "B", 1]])
        self.assertEqual(result.draws, 9)

    def test_repeat_until_two_unique_valid_results(self):
        self.gen.cf_vae = Draws([[0, 1, 0], [.501, 0, 1], [.502, 0, 1], [.7, 0, 1]])
        result = self.gen.generate_counterfactuals(self.query, 2, desired_class=1, draw_batch=3)
        self.assertEqual(result.draws, 4)
        self.assertEqual(result.final_cfs_df.values.tolist(), [[50, "B", 1], [62, "B", 1]])
        self.assertEqual(result.test_instance_df["class"].tolist(), [0])
        with self.assertRaises(ValueError):
            self.gen.generate_counterfactuals(self.query, 1, desired_class=0)

    def test_gate_uses_final_values_even_when_soft_prediction_flips(self):
        class Middle(torch.nn.Module):
            def forward(self, x):
                score = ((x[:, 2] > .1) & (x[:, 2] < .9)).float()
                return torch.stack([1-score, score], dim=1)
        self.gen.pred_model = Middle()
        self.gen.cf_vae = Draws([[.3, .2, .8]])
        result = self.gen.generate_counterfactuals(self.query, 1, max_draws=4, strict=False)
        self.assertTrue(result.final_cfs_df.empty)

    def test_multiple_queries_and_nonfinite_rows(self):
        self.gen.cf_vae = Draws([[.1, 0, float("nan")], [.2, 0, 1], [.5, 1, 0]])
        rows = self.data.data_df.iloc[:2].drop(columns="class")
        q, cf = self.gen.sample_many(rows, 1, max_draws=4)
        self.assertEqual(q.draws.tolist(), [2, 3])
        self.assertEqual(cf.prediction.tolist(), [1, 0])
        with self.assertRaisesRegex(ValueError, "sample_many"):
            self.gen.generate_counterfactuals(rows, 1)

    def test_fixed_columns_and_train_support(self):
        frame = self.data.data_df.assign(group=["C", "D", "D", "C"])
        data = dice_ml.Data(dataframe=frame, continuous_features=["age"], outcome_name="class")
        data.create_ohe_params(data.one_hot_encode_data(data.data_df))
        space = FeatureSpace(data, fixed=["age", "group"], support=["sector", "group"])
        pair = space.encode(frame.iloc[:2].drop(columns="class"))
        changed = space.project(pair[:1], pair[1:])
        self.assertEqual(changed.tolist(), [[0, 0, 1, 1, 0]])
        self.assertFalse(space.supported(changed).item())
        self.assertTrue(space.supported(pair).all())

    def test_diversity_gradient_separates_nearby_proposals_with_identical_display(self):
        proposal = torch.tensor([[[.021, .6, .4]], [[.023, .7, .3]]], requires_grad=True)
        x = self.gen.space.encode(self.query)
        hard = self.gen.space.project(x, proposal, straight_through=True)
        self.assertTrue(torch.equal(hard[0], hard[1]))
        loss = self.gen.diversity_loss(hard, proposal, x)
        self.assertAlmostEqual(loss.item(), 1.5)
        loss.backward()
        self.assertGreater(float(proposal.grad.abs().sum()), 0.)

    def test_only_decoder_dropout_enabled_and_state_restored(self):
        vae = self.gen.cf_vae.eval()
        with decoder_sampling(vae, True):
            self.assertTrue(vae.decoder_mean[2].training)
            self.assertFalse(vae.decoder_mean[1].training)
            self.assertFalse(vae.encoder_mean.training)
        self.assertFalse(vae.decoder_mean[2].training)

    def test_training_loss_report_matches_objective_and_predictor_stays_frozen(self):
        model = AdvancedNet(torch.zeros(1, 3)).eval()
        before = {k: v.clone() for k, v in model.state_dict().items()}
        self.gen.pred_model = model
        self.gen.train()
        row = self.gen.history[-1]
        self.assertAlmostEqual(row["total"], sum(row[k] for k in
                               ("validity", "causal", "proximity", "diversity", "kl")))
        for key, val in model.state_dict().items():
            self.assertTrue(torch.equal(val, before[key]))


if __name__ == "__main__":
    unittest.main()

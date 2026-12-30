"""Fast checks for the Adult example. No training or downloads required."""
import contextlib
import io
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pandas as pd
import torch

import dice_ml
from dice_ml.explainer_interfaces.feasible_base_vae import FeasibleBaseVAE, SamplingLimitError


class ExampleTests(unittest.TestCase):
    def setUp(self):
        frame = pd.DataFrame({
            "age": [20, 40, 60, 80],
            "sector": ["A", "B", "B", "A"],
            "class": [0, 1, 1, 0],
        })
        self.data = dice_ml.Data(dataframe=frame, continuous_features=["age"], outcome_name="class")
        self.data.create_ohe_params(self.data.one_hot_encode_data(frame))
        self.query = frame.iloc[[0]].drop(columns="class")

    def test_query_retains_numeric_feature_and_unseen_in_query_category(self):
        q = self.data.get_ohe_min_max_normalized_data(self.query)
        self.assertEqual(q.shape, (1, 3))
        self.assertEqual(q.loc[0, "sector_B"], 0)
        self.assertEqual(q.loc[0, "age"], 0)
        raw = pd.DataFrame({"age": [20.75], "sector": ["A"]})
        self.assertEqual(self.data.one_hot_encode_data(raw).loc[0, "age"], 20.75)

    def generate(self, label):
        self.decoder = Mock()
        self.decoder.encoded_categorical_feature_indexes = [[1, 2]]
        self.decoder.compute_elbo.side_effect = lambda *a: (
            a[0], torch.tensor([[1., 0., 1.]]), torch.tensor([label]))
        example = SimpleNamespace(
            cf_vae=self.decoder, data_interface=self.data, save_path="unused",
            pred_model=lambda x: torch.tensor([[1., 0.]]), batch_size=32)
        with patch("torch.load", return_value={}), contextlib.redirect_stdout(io.StringIO()):
            return FeasibleBaseVAE.generate_counterfactuals(example, self.query, total_CFs=2)

    def test_same_class_stops_after_one_hundred_draws(self):
        with self.assertRaises(SamplingLimitError):
            self.generate(0)
        self.assertEqual(self.decoder.compute_elbo.call_count, 100)

    def test_distance_metrics_exclude_outcome_column(self):
        result = self.generate(1)
        self.assertEqual(list(result.final_cfs_df.columns), ["age", "sector", "class"])
        self.assertEqual(result.final_cfs_df["class"].tolist(), [1, 1])
        self.assertEqual(result.test_instance_df["class"].tolist(), [0])


if __name__ == "__main__":
    unittest.main()

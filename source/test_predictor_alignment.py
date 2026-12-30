"""Regression checks for training/inference consistency in the Adult pipeline."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset

import dice_ml
from dice_ml.utils.helpers import get_base_gen_cf_initialization
from dice_ml.utils.neuralnetworks import AdvancedNet, FFNetwork, train_and_save_model


class PredictorTests(unittest.TestCase):
    def test_single_logit_network_outputs_probabilities_and_regression_values(self):
        x = torch.zeros(3, 4)
        for classification, expected in [(True, .5), (False, 1.5)]:
            net = FFNetwork(4, is_classifier=classification)
            with torch.no_grad():
                for p in net.parameters():
                    p.zero_()
            torch.testing.assert_close(net(x), torch.full((3, 1), expected))

    def test_classifier_keeps_probabilities_for_dice(self):
        x = torch.randn(4, 3)
        net = AdvancedNet(x).eval()
        raw = net.logits(x)
        self.assertEqual(raw.shape, (4, 2))
        torch.testing.assert_close(net(x), raw.softmax(dim=1))

    def test_training_uses_raw_scores_and_can_run_without_saving(self):
        x = torch.randn(6, 3)
        training = TensorDataset(x, torch.tensor([1, 0, 1, 0, 1, 0]))
        with patch.object(AdvancedNet, 'forward', side_effect=AssertionError("Unexpected softmax")), \
                patch("torch.save") as save:
            net = train_and_save_model(training, x, model_path=None, epochs=1)
        save.assert_not_called()
        self.assertFalse(net.training)


class ColumnOrderTests(unittest.TestCase):
    def setUp(self):
        frame = pd.DataFrame({
            "age": [17, 90, 45],
            "sector": ["A", "B", "B"],
            "education-num": [1, 16, 9],
            "hours-per-week": [1, 99, 35],
            "class": [0, 1, 0],
        })
        self.data = dice_ml.Data(
            dataframe=frame,
            continuous_features=["age", "hours-per-week", "education-num"],
            continuous_features_precision={"hours-per-week": 2},
            permitted_range={"age": [20, 70]},
            outcome_name="class",
        )

    def test_reordered_query_matches_training_and_round_trips(self):
        data = self.data
        expected = data.normalize_data(data.one_hot_encode_data(data.data_df)).drop(columns="class")
        raw = data.data_df.iloc[[2], ::-1]
        encoded = data.get_ohe_min_max_normalized_data(raw)
        self.assertEqual(list(encoded.columns), list(expected.columns))
        np.testing.assert_allclose(encoded.values, expected.iloc[[2]].values)
        restored = data.get_inverse_ohe_min_max_normalized_data(encoded.to_numpy())
        self.assertEqual(restored.iloc[0].to_dict(), raw[data.feature_names].iloc[0].to_dict())

    def test_unknown_category_does_not_create_all_zero_group(self):
        raw = self.data.data_df.iloc[[0]].assign(sector="Other")
        with self.assertRaisesRegex(ValueError, "sector_Other"):
            self.data.get_ohe_min_max_normalized_data(raw)

    def test_numeric_weights_use_training_ranges_at_encoded_indexes(self):
        data = self.data
        data.one_hot_encoded_data = data.one_hot_encode_data(data.data_df)
        *_, low, high, precision = data.get_data_params_for_gradient_dice()
        self.assertEqual(low, [20, 1, 1])
        self.assertEqual(high, [70, 16, 99])
        self.assertEqual(precision, [0, 0, 2])
        fake = SimpleNamespace(encoder_mean=torch.nn.Linear(1, 1),
                               encoder_var=torch.nn.Linear(1, 1),
                               decoder_mean=torch.nn.Linear(1, 1))
        with patch("dice_ml.utils.sample_architecture.vae_model.CF_VAE2", return_value=fake):
            _, weights, _, _ = get_base_gen_cf_initialization(
                data, 2, None, low, high, 0., 0., 1, 0., 0., 0., 0.01)
        self.assertEqual(weights, {0: [17, 90], 1: [1, 16], 2: [1, 99]})


if __name__ == "__main__":
    unittest.main()

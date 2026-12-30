"""Small graph regression tests, independent of LiNGAM's choice of edges."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

import dice_ml
from dice_ml.utils.causal_graph import CausalGraph


class GraphTests(unittest.TestCase):
    def setUp(self):
        # Deliberately give the graph a different order from the classifier.
        frame = pd.DataFrame({
            "years": [1, 4, 7, 10, 12, 16],
            "job_type": ["a_0", "a_0", "b", "b", "c", "c"],
            "hours": [20, 32, 48, 39, 52, 91],
            "class": [0, 0, 0, 1, 1, 1],
        })
        self.data = dice_ml.Data(dataframe=frame, continuous_features=["hours", "years"],
                                 outcome_name="class")
        encoded = self.data.normalize_data(self.data.one_hot_encode_data(frame))
        self.x = torch.from_numpy(encoded[self.data.ohe_encoded_feature_names].to_numpy(dtype=np.float32))
        self.values = np.column_stack([frame.hours, frame.years, [0, 0, .5, .5, 1, 1]])
        # One job equation, even though job_type has three indicator columns.
        self.b = np.array([[0., 2., 10.], [0., 0., 0.], [0., .05, 0.]])

    def fit_known_graph(self):
        with patch("dice_ml.utils.causal_graph.DirectLiNGAM") as fit:
            fit.return_value.adjacency_matrix_ = self.b
            graph = CausalGraph.fit(self.data, roots=["years"], seed=7)
            np.testing.assert_allclose(fit.return_value.fit.call_args.args[0], self.values)
            prior = fit.call_args.kwargs["prior_knowledge"]
            np.testing.assert_array_equal(prior[1], [0, -1, 0])
            self.assertEqual(fit.call_args.kwargs["random_state"], 7)
        return graph

    def test_original_units_and_named_columns(self):
        graph = self.fit_known_graph()
        self.assertEqual(graph.node_names, ("hours", "years", "job_type"))
        self.assertEqual(graph.n_nodes, 3)
        self.assertEqual(graph.child_mask.tolist(), [True, False, True])
        values = self.values
        residuals = np.column_stack([
            values[:, 0] - 2 * values[:, 1] - 10 * values[:, 2],
            values[:, 1],
            values[:, 2] - .05 * values[:, 1],
        ])
        expected = (residuals - residuals.mean(0)) / residuals.std(0)
        np.testing.assert_allclose(graph(self.x).numpy(), expected, atol=1e-6)

    def test_only_children_contribute_and_input_receives_gradient(self):
        graph = self.fit_known_graph()
        proposed = torch.stack([self.x.flip(0), self.x.roll(2, 0)]).requires_grad_()
        change = graph(proposed) - graph(self.x)
        loss = graph.loss(proposed, self.x)
        torch.testing.assert_close(loss, change[:, :, [0, 2]].square().mean())
        loss.backward()
        self.assertTrue(torch.isfinite(proposed.grad).all())
        self.assertGreater(proposed.grad.abs().sum().item(), 0)
        self.assertEqual(graph.loss(self.x, self.x).item(), 0)

    def test_edgeless_loss_and_reload(self):
        graph = CausalGraph.fit(self.data, roots=self.data.feature_names)
        proposed = self.x.flip(0).requires_grad_()
        loss = graph.loss(proposed, self.x)
        self.assertEqual(loss.item(), 0)
        loss.backward()
        torch.testing.assert_close(proposed.grad, torch.zeros_like(proposed))
        fitted = self.fit_known_graph()
        graph.load_state_dict(fitted.state_dict())
        torch.testing.assert_close(graph(self.x), fitted(self.x))
        torch.testing.assert_close(graph.loss(proposed, self.x), fitted.loss(proposed, self.x))

    def test_constant_encoded_node_stays_finite(self):
        # Each category now has the same class mean, with no variation to regress.
        self.data.data_df["class"] = [0, 1, 0, 1, 0, 1]
        graph = CausalGraph.fit(self.data, roots=["hours", "years"])
        torch.testing.assert_close(graph(self.x)[:, 2], torch.zeros(len(self.x)))
        self.assertFalse(graph.child_mask.any())

    def test_unknown_root_fails(self):
        with self.assertRaisesRegex(ValueError, "Unknown graph roots"):
            CausalGraph.fit(self.data, roots=["typo"])


if __name__ == "__main__":
    unittest.main()

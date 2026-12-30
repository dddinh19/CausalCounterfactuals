# CausalCounterfactuals

**How can a model explain a different prediction while respecting relationships between features?** A counterfactual explanation proposes changes to an input that would change a classifier's prediction. This research explores how an estimated graph of feature relationships can guide those changes.

[Read the paper](https://doi.org/10.1007/s10489-025-06945-w) · [Explore the Adult example](source/main.py) · [Inspect the generator](source/dice_ml/utils/sample_architecture/vae_model.py)

## How the example works

The [Adult income example](source/main.py) requests ten alternative inputs for one held-out row. It checks the classifier’s output again after the generator converts its continuous proposals into discrete categories and rounds numeric features.

| Step | Implementation |
| --- | --- |
| Prepare the data | Clean [Adult](datasets/adult.csv) and make a stratified 80/20 train–test split with `random_state=1`. |
| Estimate feature relationships | Encode categorical features using training-set class means. Fit DirectLiNGAM with prior knowledge, then map its adjacency matrix to the one-hot feature space. |
| Train the predictor | Fit the [PyTorch classifier](source/dice_ml/utils/neuralnetworks.py) on normalized training features. |
| Generate alternatives | The [modified DiCE explainer](source/dice_ml/explainer_interfaces/feasible_model_approx.py) passes the graph to [`CF_VAE2`](source/dice_ml/utils/sample_architecture/vae_model.py), a variational autoencoder. Inspect the decoded inputs and the classifier’s new predictions. |

The graph depends on modeling assumptions, encoding choices and prior knowledge. A change in the classifier's output alone cannot establish that an intervention would change someone's income. When inspecting candidates, check the predicted class, the features that changed and whether those changes are feasible.

## Run the Adult example

Use Python 3.11 from a fresh checkout. The [example environment](requirements-example.txt) installs the dependencies for the PyTorch experiment. Running the entry point from the repository root loads the modified DiCE package under `source/`.

```sh
git clone https://github.com/dddinh19/CausalCounterfactuals.git
cd CausalCounterfactuals
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-example.txt
.venv/bin/python source/test_adult_example.py -v
.venv/bin/python source/main.py --max-queries 10
```

On Windows, use `.venv\Scripts\python.exe` for the environment's Python interpreter. The script starts training when imported. Running it writes classifier weights to `model_weights_adult.pth` in the working directory and generator weights under `source/dice_ml/utils/sample_trained_models/`. Copy earlier checkpoints elsewhere before rerunning.

## Reading the output

- The [three quick tests](source/test_adult_example.py) exercise one-hot encoding, the sampling limit and the feature columns used for distance metrics. They need no model training.
- By default, the program tries only the first held-out row. The command above evaluates the first ten rows in split order and reports every query, including failures. Each proposal has a budget of 100 draws. Exhausting this budget leaves feasibility unresolved.
- Each candidate table reports the predicted class after decoding. A candidate is a successful model counterfactual only when that prediction differs from the original. The summary counts all attempted rows, completed proposal sets and rows with at least one verified prediction change. These ten queries illustrate the method. They do not estimate performance on the full test set.

## Reproducibility

The [earlier research snapshot](https://github.com/dddinh19/CausalCounterfactuals/tree/e783e35f12c0b53925564af21d20511379a9669a) preserves the original example. The current entry point uses repository-relative paths, fixes input encoding and metric calculation, bounds sampling and rechecks predictions. The DirectLiNGAM estimation, classifier training and VAE training objectives are unchanged.

A [Sangiovese CSV](datasets/sangiovese_data.csv) is also included. The [DiCE tests](source/tests/) cover the broader framework and may require additional packages. For research comparisons, record dependency versions, training seeds and checkpoints, and refer to the paper for the experimental protocol. The fixed split alone does not guarantee identical neural network outputs across runs.

## Publication and attribution

[**Enhancing counterfactual explanations with causal inference: integrating DirectLiNGAM and variational autoencoders for constraint-aware generation**](https://doi.org/10.1007/s10489-025-06945-w). *Applied Intelligence* (2025).

This work extends [DiCE](https://github.com/interpretml/DiCE), originally developed by Microsoft Corporation. See R. K. Mothilal, A. Sharma and C. Tan, *Explaining Machine Learning Classifiers through Diverse Counterfactual Explanations*, Conference on Fairness, Accountability, and Transparency (2020). The [MIT license](LICENSE) retains Microsoft's copyright and permission notice.

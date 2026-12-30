# CausalCounterfactuals

**Which changes to an input would reverse a classifier's prediction?** This example trains a binary classifier on the [Adult income dataset](datasets/adult.csv) and a conditional variational autoencoder (VAE) to propose alternatives. It uses a graph estimated by DirectLiNGAM to penalize changes that disrupt learned relationships between features.

[Read the paper](https://doi.org/10.1007/s10489-025-06945-w) · [Run the example](source/main.py) · [Inspect the training loss and sampler](source/dice_ml/explainer_interfaces/feasible_base_vae.py) · [Verify exported predictions](source/verify_adult.py)

The current implementation revises the classifier loss, generator architecture, graph penalty, constraints and evaluation. The results below describe this implementation. For the original research code, see the [research snapshot](https://github.com/dddinh19/CausalCounterfactuals/tree/e783e35f12c0b53925564af21d20511379a9669a). The [preceding example](https://github.com/dddinh19/CausalCounterfactuals/tree/b5605267d1d1a7b4d78a5c3d19899e5c91adb264) is also available.

## Run the first ten examples

Use Python 3.11. From the repository root, the scripts import the bundled version of DiCE. Training uses the local CSV and runs on CPU. Importing the entry point does not start training.

```sh
git clone https://github.com/dddinh19/CausalCounterfactuals.git
cd CausalCounterfactuals
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-example.txt
python source/main.py --max-queries 10 --output runs/ten
python source/verify_adult.py runs/ten
```

On Windows, activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell. Each run needs a new output directory. Omit `--output` to create a unique one under `runs/`. Without a query flag the script evaluates the first row.

The verifier reads the exported CSVs, reconstructs the held-out rows and one-hot columns independently of the generator, and loads the saved classifier. It checks the original and final predictions, feature constraints, duplicates within each query, draw budgets and reported counts. It exits with an error if a check fails.

## What counts as a success?

A query is complete when it has ten distinct **decoded** rows predicted as the opposite class. The source label is the classifier's prediction for the original row. Class 0 represents income at or below $50K and class 1 represents income above $50K.

1. Fit the [classifier](source/dice_ml/utils/neuralnetworks.py) with cross-entropy on raw logits. Its prediction API returns probabilities. Freeze the classifier while training the VAE.
2. Estimate the [graph](source/dice_ml/utils/causal_graph.py) using training rows only. Categorical nodes use the class mean for each level. The graph maps 85 classifier inputs back to ten original features. The penalty measures changes in standardized residuals for nodes with parents.
3. Condition the [generator](source/dice_ml/utils/sample_architecture/vae_model.py) on the query, graph residuals and target. Train with a logit margin balanced across flip directions, proximity, graph consistency, latent regularization and diversity. The forward pass uses rounded numbers and hard one-hot choices. Gradients use the continuous proposals.
4. [Keep age, race, sex and native country fixed](source/dice_ml/utils/feature_space.py). Accept only combinations of marital status, relationship and sex seen in training. CSVs retain the original field name `matiral-status`.
5. Draw new latent samples with decoder dropout enabled and batch normalization frozen. Round values, select one category per group, reject invalid rows and remove duplicates within each query. Re-encode the displayed values and confirm the predicted class again.

Sampling stops once the requested count is reached or the query uses its budget. By default, `--total-cfs 10 --max-draws 2000` applies separately to each input. A shortfall means the search exhausted its budget. A feasible alternative may still exist. The single-query API raises `SamplingLimitError` with the partial result in `.result` by default. Use `strict=False` to return it directly.

## Reproduce the checks

The stratified split uses `random_state=1` and yields 24,129 training rows and 6,033 test rows. The optional validation run splits off part of the training data and returns rows with previously unseen categories to the inner training set. Each test run fits both models from scratch on the full training partition.

```sh
python source/main.py --validation --all --seed 42 --output runs/validation
python source/verify_adult.py runs/validation
for seed in 42 17 71
do
    python source/main.py --all --seed "$seed" --output "runs/test-$seed"
    python source/verify_adult.py "runs/test-$seed"
done
python source/main.py --reuse runs/test-42 --max-queries 10 --output runs/replay
python source/verify_adult.py runs/replay
```

Observed CPU runs used Python 3.11.7, PyTorch 2.8.0, 50 classifier epochs, 25 generator epochs and sampling seed 1. The [example requirements](requirements-example.txt) list the remaining dependencies. Training seeds affect the predictions being explained as well as the generator. Results can also depend on the platform, batch composition and sampling seed.

| Split | Training seed | Classifier accuracy | All 10 | 1–9 | None | Verified rows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Validation | 42 | 83.00% | 2,408 / 2,412 | 4 | 0 | 24,100 |
| Test | 42 | 83.42% | 6,033 / 6,033 | 0 | 0 | 60,330 |
| Test | 17 | 83.72% | 6,033 / 6,033 | 0 | 0 | 60,330 |
| Test | 71 | 83.54% | 5,910 / 6,033 | 97 | 26 | 59,499 |

For seed 42, 4,813 test queries required a 0 → 1 flip and 1,220 required a 1 → 0 flip. For seed 71 all 123 incomplete queries were in the 0 → 1 direction. These counts measure how often sampling found ten verified changes for a particular model. The held-out examples have also been used for debugging, so treat these as engineering checks.

Distinct alternatives can differ by just one numeric value. For seed 42, the ten alternatives averaged 5.11 distinct categorical patterns per query and changed 4.90 of ten features per alternative. A prediction change and a small graph penalty cannot establish that an intervention is realistic or would change someone's income.

## Inspect a run

| File | Contents |
| --- | --- |
| `queries.csv` | Every original row, its predicted class, target, draws and number found. Draws count through the last required success or the budget, even if a whole batch was computed. |
| `counterfactuals.csv` | Accepted alternatives and their predictions. Join to `queries.csv` on `query_id`. |
| `summary.json` | Completion by direction, shortfalls, classifier metrics on the full evaluation split and diagnostics for returned rows. |
| `config.json` | Split, seeds, column order, fixed fields, support rule and sampling settings. |
| `classifier.pt`, `generator.pt` | Model state dictionaries for the current architecture. Use `--reuse` with the same split to skip neural network training. |
| `loss.csv` | Epoch averages of the weighted generator loss terms, written during training. |

Use `--sampling-seed` to vary the draws for a fitted model or `--no-mc-dropout` to sample with latent noise alone. Keep the original data and software versions when reusing checkpoints. Earlier generator checkpoints use a different architecture.

## Offline regression tests

```sh
cd source
python -m unittest test_adult_example test_causal_graph test_predictor_alignment
```

These tests cover the predictor, graph mapping, feature order, training objective, sampling and decoded output checks. The inherited [DiCE suite](source/tests/) has additional dependencies and fixtures outside the Adult example. The repository also includes [Sangiovese data](datasets/sangiovese_data.csv). The commands and measurements above apply to Adult.

## Publication and attribution

[**Enhancing counterfactual explanations with causal inference: integrating DirectLiNGAM and variational autoencoders for constraint-aware generation**](https://doi.org/10.1007/s10489-025-06945-w). *Applied Intelligence* (2025).

This work extends [DiCE](https://github.com/interpretml/DiCE), originally developed by Microsoft Corporation. See R. K. Mothilal, A. Sharma and C. Tan, *Explaining Machine Learning Classifiers through Diverse Counterfactual Explanations*, Conference on Fairness, Accountability, and Transparency (2020). The [MIT license](LICENSE) retains Microsoft's copyright and permission notice.

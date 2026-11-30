# Hate-speech detection: balancing versus threshold tuning

CISC 473 project by Eldar Numanovic and Lucas Newell.

We compare whether class-balanced training improves hate-speech detection beyond adjusting the decision threshold, and whether the relative performance of these methods persists under meaning-preserving lexical substitutions. The experiment compares BERT-base and HateBERT using unweighted cross-entropy, inverse-frequency weighted cross-entropy, and random oversampling, each with seeds 42, 123, and 999 (18 trained configurations).

## Experiment

- **Dataset:** `cardiffnlp/tweet_eval`, configuration `hate`; 9,000 training, 1,000 validation, and 2,970 test examples. Labels: `0 = non-hate`, `1 = hate`. Training contains 5,217 non-hate and 3,783 hate examples, so imbalance is modest.
- **Backbones:** `google-bert/bert-base-uncased` and `GroNLP/hateBERT`, fine-tuned for two-class classification.
- **Training:** three epochs; AdamW, learning rate `2e-5`, weight decay `0.01`, constant learning rate; physical batch size 1 and gradient accumulation over 16 examples; maximum token length 128. Training and evaluation scripts explicitly require Apple MPS.
- **Weighted loss:** class weight `N / (2 × class count)`, computed from training labels. Weighted per-example losses are averaged by example count, preserving weighting at batch size 1.
- **Oversampling:** replacement sampling with inverse-class-frequency sampling weights, 9,000 draws per epoch and equal expected class proportions. Training budgets are matched.
- **Primary checkpoint:** greatest validation macro-F1 at threshold 0.5; exact epoch ties favor the earlier epoch.
- **Thresholds:** default 0.5 and validation-tuned threshold, searched on a 0.001 grid from 0 to 1. Ties favor proximity to 0.5, then the lower threshold. Frozen before test evaluation.
- **Robustness:** 200 accepted test pairs (100 per gold class), each with one reviewed lexical substitution. The accepted set follows review of 628 candidates, including 428 exclusions. This is a selected perturbation subset, not a representative sample of every possible wording change.

We report macro-F1, hate-class precision and recall, false-positive rate (FPR), and average precision (AP), plus precision–recall curves and class-specific prediction transitions. AP is the step-weighted average-precision statistic, not trapezoidal PR area. Aggregates use mean and sample standard deviation across three seeds; balancing differences are matched by model and seed against the tuned unweighted baseline.

## Start with the saved results

| Location | Contents |
|---|---|
| [Final analysis](results/final_test_analysis/summary.txt) | Main test and robustness summaries |
| [PR curves](results/final_test_analysis/test_pr_comparisons.png) | Competing strategies, separately by model and seed |
| [Raw final evaluation](results/final_test_20261129_172135/) | Frozen evaluation configuration, full-test and paired scores, metrics, transitions, completion marker |
| [Validation summaries](results/validation_summary/) | Validation comparisons |
| [Checkpoint sensitivity](results/checkpoint_sensitivity/) | Validation-only comparison of F1-based and AP-based checkpoint selection |
| [Frozen model protocol](protocols/final_evaluation/) | Selected epochs, checkpoints, thresholds, and source hashes |
| [Frozen perturbation protocol](protocols/frozen_robustness_test/) | Accepted pairs, review decisions, and integrity manifest |
| [Overlap analysis](results/test_overlap_analysis/summary.txt) | Post-hoc exact train–test text overlap analysis |
| [Error analysis](results/error_analysis/summary.txt) | Confusion counts, class transitions, individual flips, and error-review sample |
| [Qualitative notes](results/qualitative_review/review_notes.txt) | AI-authored interpretation, explicitly not human-adjudicated |

The completed final evaluation contains 18 configurations, 2,970 full-test examples per configuration, and 200 original/modified pairs per configuration. Test macro-F1 is substantially lower than validation macro-F1. Balancing does not consistently improve results across models and seeds. Low prediction-flip rates should not be interpreted as accuracy: an incorrect prediction may remain unchanged.

CSV units differ by artifact: raw metrics and per-seed differences use proportions; `final_test_analysis` aggregate means and SDs use percentages or percentage points. The overlap summary CSV retains proportions. Confusion and transition counts are integers. A flip event is one example in one configuration; events across configurations are not independent examples.

## Environment

The experiments ran on a 2020 Apple M1 MacBook Air with 8 GB memory, Python 3.11.5, and MPS. `requirements.txt` records the pinned experimental environment; installation on a fresh machine has not been independently verified. First-time model/dataset downloads need internet access. Saved-score analyses do not need model weights or GPU inference.

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`checkpoints/` is ignored by Git and is not supplied by cloning the repository. Exact inference replay requires the original local checkpoint directories named in `protocols/final_evaluation/frozen_configurations.json`. Retraining creates new timestamped runs; it does not recreate the original checkpoint paths or guarantee bit-identical predictions. Original model and dataset downloads were not revision-pinned in the training scripts.

## Reproduce analyses from saved predictions

Run from the repository root with the environment activated. Use new output directories: analysis scripts refuse to overwrite existing outputs. These commands recompute summaries without training, inference, or threshold changes.

```bash
python scripts/summarize_final_test.py \
  results/final_test_20261129_172135 \
  --output-dir results/reproduced_final_test_analysis
```

This verifies metrics and transitions against the saved scores and recreates summary tables and figures.

Overlap and error analyses additionally use the local Hugging Face Arrow dataset cache. Locate the directory containing `tweet_eval-train.arrow`, `tweet_eval-validation.arrow`, and `tweet_eval-test.arrow`. If it is absent, download the dataset first:

```bash
python -c "from datasets import load_dataset; d = load_dataset('cardiffnlp/tweet_eval', 'hate'); print(d['train'].cache_files)"
```

Replace the example path below with that cache directory:

```bash
DATASET_CACHE='/absolute/path/to/tweet_eval/cache/directory'

python scripts/analyze_test_overlap.py \
  --evaluation results/final_test_20261129_172135 \
  --dataset-cache "$DATASET_CACHE" \
  --output-dir results/reproduced_test_overlap_analysis

python scripts/build_error_analysis.py \
  --repo . \
  --evaluation results/final_test_20261129_172135 \
  --dataset-cache "$DATASET_CACHE" \
  --output-dir results/reproduced_error_analysis

python scripts/annotate_error_review.py \
  --analysis-dir results/reproduced_error_analysis \
  --output-dir results/reproduced_qualitative_review
```

The last script materializes fixed AI-authored notes for the original selected 40 cases; it does not call an AI service or perform human review. It recreates the CSV artifacts and manifest; the explanatory `review_notes.txt` is a separately authored document. No gold labels are changed.

## Training a new experimental run

The six training entry points are:

| Model | Unweighted | Weighted | Oversampling |
|---|---|---|---|
| BERT | `scripts/train_baseline.py` | `scripts/train_weighted.py` | `scripts/train_oversampling.py` |
| HateBERT | `scripts/train_hatebert_baseline.py` | `scripts/train_hatebert_weighted.py` | `scripts/train_hatebert_oversampling.py` |

Each accepts `--seed`, `--epochs`, and `--smoke`. Example:

```bash
python scripts/train_baseline.py --seed 42 --smoke
python scripts/train_baseline.py --seed 42 --epochs 3
```

For a full replication, run each of the six scripts for seeds 42, 123, and 999. After each full training run, tune its threshold using its newly created results directory:

```bash
python scripts/tune_threshold.py results/NEW_RUN_DIRECTORY
```

Do not tune against test scores. Do not replace the historical frozen manifests with newly trained runs. The aggregate validation scripts discover run folders; use a separate checkout/output collection for a new 18-run experiment to avoid mixing historical and replicated runs.

## Replay frozen inference with original checkpoints

This is optional and requires all original checkpoint folders and MPS. It is not required to regenerate analysis tables.

```bash
python scripts/evaluate_final_test.py --check-only
python scripts/evaluate_final_test.py --smoke
python scripts/evaluate_final_test.py --output-dir results/replayed_final_test
```

The check validates frozen annotation hashes, source metadata, dataset contents, and checkpoint locations. Smoke mode scores synthetic text only. Full replay keeps the original selected checkpoints and thresholds fixed; it must not be followed by test-driven tuning. File-existence and metadata checks alone do not prove historical checkpoint-weight identity.

## Interpretation and provenance

- Checkpoint-selection sensitivity is a validation analysis. AP-based selection changes the selected epoch in 9 of 18 runs; alternative epoch weights were not all retained, so this is not an alternative-checkpoint test comparison.
- The post-hoc overlap analysis identifies 233 test rows with exact training-text matches, including 91 with an opposite-label training match. Excluding overlaps leaves 2,737 examples and changes mean tuned macro-F1 by less than 0.11 percentage points for every model/strategy. This is supplementary, not a replacement test set or a causal explanation of the validation–test gap.
- The error sample is deliberately selected: 20 cases per gold class ranked by error count across runs, with test index breaking ties. Its category frequencies are not estimates of population error frequencies.
- Robustness substitutions were AI-assisted and jointly reviewed in person by Eldar and Lucas. The later qualitative error notes are separately labeled AI-authored and have not been human-adjudicated. Do not conflate these two review processes.
- Predictions and labels reflect this benchmark's task definition. A non-hate label does not imply that the text is harmless. Context, quotation, target group, and annotation ambiguity limit interpretation.
- Three seeds describe limited training variation; they do not establish statistical significance. These research classifiers have not been validated for deployment as moderation systems.

The data and example files contain offensive and hateful language retained for research analysis. Dataset and model licensing/usage conditions remain those of their upstream sources; this repository does not grant new rights to upstream material.

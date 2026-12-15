## Statistical uncertainty estimation (95% confidence intervals)

This directory contains bootstrap and paired bootstrap based statistical evaluation of MIRACLE-C and its comparator models on the held-out, outcome enriched test cohort. It quantifies sampling uncertainty in discrimination, probability accuracy, calibration and clinical decision utility, including paired differences between MIRACLE-C and each comparator.

### Overview of the files

- [`uncertainty_metrics.py`](uncertainty_metrics.py): Calculates individual model and paired percentile bootstrap confidence intervals.
- [`model_manifest_example.json`](model_manifest_example.json): Example mapping from model names to JSON files containing held-out probabilities and binary PPC labels.
- [`outputs/`](outputs/): Destination for the generated Excel workbooks.

### Metrics and bootstrap methodology

| Evaluation domain | Metrics | Resampling in the current script |
|:---|:---|:---|
| Discrimination | AUROC, sensitivity at FPR 0.20 and 0.30 | Ordinary patient level bootstrap |
| Probability accuracy and calibration | Weighted Brier score, log-loss, five-bin ECE, CITL, calibration slope | Outcome-stratified patient level bootstrap |
| Clinical decision utility | Net benefit at predicted-risk thresholds 0.10, 0.20, and 0.30 | Outcome-stratified patient level bootstrap |

The default settings are 2,000 bootstrap replicates, 95% percentile confidence intervals (2.5th and 97.5th percentiles) and random seed 42. Individual model bootstrapping estimates uncertainty for each model. Paired bootstrapping uses identical resampled patient indices for MIRACLE-C and the comparator to estimate the distribution of their metric difference.

Discrimination metrics are unweighted. Probability accuracy, calibration and net benefit are standardized to the source-cohort PPC prevalence of 812/3094 (approximately 26.24%). Calibration regression estimates CITL and joint intercept/slope.

### Running the analysis

Replace the placeholder paths in `model_manifest_example.json` with paths to saved prediction files. Each model JSON must contain arrays in the following format (synthetic illustration only):

```json
{
  "y_test": [0, 1, 0, 1],
  "y_pred_proba": [0.12, 0.71, 0.25, 0.64]
}
```

`y_test` contains binary PPC labels and `y_pred_proba` contains corresponding predicted PPC probabilities in [0, 1]. All models must contain the same held-out patients in exactly the same order for paired analysis. Retain the model key `MIRACLE_C`, which is used as the paired comparison reference. The manifest's `output_csv` field is not consumed by this script.

The script uses `model_manifest_example.json` and `outputs/` by default. It evaluates already generated probabilities and does not retrain models or fit post-hoc calibrators.

### Interpretation and data availability

Paired differences are calculated as MIRACLE-C minus comparator. Positive differences favor MIRACLE-C for AUROC, sensitivity, and net benefit. Negative differences favor MIRACLE-C for Brier score, log-loss, and ECE. For CITL and calibration slope, assess closeness to 0 and 1, respectively, rather than the sign of the difference.

These are pointwise confidence intervals, conditional on fixed model predictions and target prevalence, not patient specific predictive uncertainty or uncertainty across retraining runs. No multiplicity adjustment is applied.

A 0.20 FPR operating point (80% specificity) is not a predicted risk threshold of 0.20. Patient level predictions and labels are withheld because of patient privacy and institutional governance. Synthetic data may be used to exercise the implementation but cannot reproduce the clinical results.
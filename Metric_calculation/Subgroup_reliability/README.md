## Subgroup reliability analysis

This directory contains the evaluation pipeline for assessing MIRACLE-C and comparator models across clinically relevant patient subgroups in the held-out, outcome enriched test split. The analysis examines discrimination, probability accuracy, calibration and clinical decision utility, together with sampling uncertainty and paired model differences.

### Overview of the files

| File | Description |
|:---|:---|
| [`aligned_predictions_generator.py`](aligned_predictions_generator.py) | Combines saved model predictions into a patient level CSV and exports clinical metadata. |
| [`categorical_decode_grouping_script.py`](categorical_decode_grouping_script.py) | Decodes clinical categorical variables and derives subgroup definitions from the 17 clinical features. |
| [`subgroup_analysis.py`](subgroup_analysis.py) | Computes subgroup metrics, percentile bootstrap confidence intervals, paired differences and forest plots. |
| [`better_forest_plot.py`](better_forest_plot.py) | Generates additional better AUROC and paired ΔAUROC forest plots from the saved results. |
| [`config.json`](config.json) | Specifies input paths, model columns, subgroup definitions to evaluate, thresholds, prevalence and bootstrap settings. |
| [`data/`](data/) | Contains the clinical feature list, categorical vocabulary and output directory for subgroup reliability. |

### Evaluation methodology

- **Subgroups:** Age, recorded gender, BMI, FEV1, DLCO, smoking status and pack-years, prior cardiothoracic surgery, preoperative chemotherapy and radiation, ECOG, ASA, tumor size, clinical T/N/M stage, and surgical procedure. Each feature is evaluated separately. Main forest plots focus on age, recorded gender, FEV1, DLCO, and procedure.
- **Discrimination:** Unweighted AUROC and maximum sensitivity at empirical subgroup FPR ≤ 0.20 and 0.30.
- **Probability accuracy and calibration:** Prevalence weighted Brier score, log-loss, five-bin ECE, mean predicted risk, observed-minus-predicted risk, and, where estimable, calibration-in-the-large (CITL), joint calibration intercept and slope.
- **Clinical utility:** Net benefit, net benefit relative to treat-all and net interventions avoided per 100 patients at predicted risk thresholds of 0.10, 0.20 and 0.30.
- **Prevalence adjustment:** Full test outcome weights standardize estimates to the source-cohort PPC prevalence (812/3094, approximately 26.24%). These same weights are retained within each subgroup. Subgroup prevalence is not forced to equal the overall prevalence.
- **Uncertainty:** 2,000 outcome stratified patient-level bootstrap replicates (seed 2026), shared across models and subgroups, with 95% percentile confidence intervals and paired differences (MIRACLE-C minus comparator).

By default, non missing subgroups require at least 30 patients and 10 patients per outcome class. Regression based calibration is restricted to configured models (MIRACLE-C by default), with at least 70 patients and 25 per class. Confidence intervals are flagged when too few valid bootstrap estimates are available.

### Outputs

| Output | Description |
|:---|:---|
| `subgroup_main_table.csv` | Compact summary of selected metrics and main subgroups. |
| `*.png` | Forest plots for estimable metrics and model comparisons. |

### Main Results

| Subgroup | n | Events | Pop. prev. | AUROC | Brier | Log-loss | NB 0.20 | ECE | CITL | Slope |
|:---|---:|---:|---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Age <65 | 82 | 37 | 0.203 | 0.817 [0.719, 0.906] | 0.127 [0.098, 0.162] | 0.402 [0.312, 0.505] | 0.110 [0.057, 0.174] | 0.085 [0.037, 0.132] | 0.346 [-0.099, 0.841] | 0.977 [0.600, 1.661] |
| Age ≥65 | 118 | 70 | 0.311 | 0.830 [0.749, 0.900] | 0.168 [0.143, 0.196] | 0.493 [0.422, 0.573] | 0.218 [0.158, 0.282] | 0.092 [0.064, 0.159] | 0.588 [0.262, 0.952] | 1.205 [0.824, 1.824] |
| DLCO <60% | 41 | 27 | 0.374 | 0.704 [0.511, 0.880] | 0.212 [0.159, 0.272] | 0.590 [0.456, 0.743] | 0.268 [0.135, 0.444] | 0.131 [0.078, 0.293] | NE | NE |
| DLCO ≥60% | 159 | 80 | 0.238 | 0.840 [0.772, 0.898] | 0.136 [0.119, 0.155] | 0.422 [0.366, 0.487] | 0.149 [0.113, 0.183] | 0.061 [0.045, 0.118] | 0.471 [0.222, 0.733] | 1.133 [0.810, 1.593] |
| FEV₁ <80% | 89 | 62 | 0.415 | 0.715 [0.591, 0.831] | 0.227 [0.189, 0.269] | 0.653 [0.547, 0.772] | 0.274 [0.189, 0.385] | 0.133 [0.084, 0.237] | 0.709 [NE] | 0.763 [NE] |
| FEV₁ ≥80% | 111 | 45 | 0.174 | 0.861 [0.788, 0.925] | 0.105 [0.084, 0.127] | 0.336 [0.272, 0.407] | 0.110 [0.066, 0.151] | 0.052 [0.034, 0.115] | 0.292 [-0.054, 0.651] | 1.287 [0.872, 2.009] |
| Procedure (lobectomy) | 149 | 91 | 0.327 | 0.773 [0.690, 0.849] | 0.185 [0.163, 0.210] | 0.548 [0.486, 0.619] | 0.213 [0.167, 0.267] | 0.098 [0.062, 0.156] | 0.511 [0.270, 0.786] | 1.034 [0.679, 1.577] |
| Procedure (Sublobar resection) | 40 | 10 | 0.093 | 0.867 [0.718, 0.976] | 0.061 [0.029, 0.101] | 0.218 [0.112, 0.356] | 0.050 [0.004, 0.107] | 0.047 [0.023, 0.108] | NE | NE |
| Gender (female) | 114 | 55 | 0.224 | 0.843 [0.769, 0.907] | 0.135 [0.112, 0.163] | 0.423 [0.352, 0.508] | 0.127 [0.084, 0.174] | 0.086 [0.058, 0.140] | 0.646 [0.314, 1.001] | 1.151 [0.798, 1.714] |
| Gender (male) | 86 | 52 | 0.321 | 0.786 [0.673, 0.888] | 0.171 [0.143, 0.205] | 0.496 [0.417, 0.590] | 0.234 [0.156, 0.333] | 0.068 [0.048, 0.176] | 0.324 [-0.074, 0.765] | 1.305 [0.802, 2.500] |

### Interpretation and data availability

Subgroup specific ROC operating points are descriptive and do not represent a common deployed risk threshold. Optional fixed cutoffs must be supplied from validation split, never estimated on the held-out test split. Paired differences are exploratory, without multiplicity adjustment. They do not establish equivalence, fairness, or external validity. Intervals reflect test sample uncertainty conditional on fixed predictions and target prevalence, not uncertainty from model training.

Patient-level predictions and clinical metadata are not distributed because of patient privacy and institutional governance. Synthetic inputs may be used to test the pipeline but cannot reproduce clinically meaningful results.
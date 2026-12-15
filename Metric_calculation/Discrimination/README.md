## Discrimination metrics calculation

Calculates AUROC, TPR(sensitivity)@FPR(1-specificity) = 0.2/0.3

### Overview of the files:

- [`metrics.py`](metrics.py/): Evaluates AUROC and sensitivity (TPR) at prespecified false-positive rates (FPR 0.20 and 0.30). Discrimination is evaluated on the held-out **outcome-enriched** test set without population-prevalence weighting. These operating points correspond to specificity 80% and 70%, **not** 20% or 30% predicted risk thresholds.
- [`roc.png`](roc.png/): this curve is a visualization of these analyses, not an independent validation dataset.

### Discrimination Performance

All performance metrics are reported as percentages (%).
The best performance for each metric is highlighted in **bold**.

| Model | AUC (%) | TPR@FPR=0.2 (%) | TPR@FPR=0.3 (%) |
|:------|:-------:|:-------------:|:-------------:|
| LGBM | 74.77 | 46.73 | 69.16 |
| GBC | 78.40 | 65.42 | 67.29 |
| XGB | 75.17 | 53.27 | 64.49 |
| RFC | 77.03 | 60.75 | 74.77 |
| LR | 80.86 | 73.83 | 80.37 |
| MIRACLE - Primary (DS) | 80.94 | 73.83 | 81.31 |
| MIRACLE - Primary (Llama) | 80.84 | 71.03 | 81.31 |
| MIRACLE - Primary (OpenBio) | 81.04 | 71.96 | 81.31 |
| MIRACLE - Beta (DS) | 80.94 | 73.83 | 81.31 |
| MIRACLE - Beta (Llama) | 80.84 | 71.03 | 81.31 |
| MIRACLE - Beta (OpenBio) | 81.04 | 71.96 | 81.31 |
| MIRACLE - Platt (DS) | 80.94 | 73.83 | 81.31 |
| MIRACLE - Platt (Llama) | 80.84 | 71.03 | 81.31 |
| MIRACLE - Platt (OpenBio) | 81.04 | 71.96 | 81.31 |
| MIRACLE - Temperature (DS) | 80.94 | 73.83 | 81.31 |
| MIRACLE - Temperature (Llama) | 80.84 | 71.03 | 81.31 |
| MIRACLE - Temperature (OpenBio) | 81.04 | 71.96 | 81.31 |
| **MIRACLE-C** | **82.85** | **76.64** | **85.05** |